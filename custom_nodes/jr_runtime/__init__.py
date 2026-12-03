"""RC2 operator dispatch and read-only service discovery for the pinned Omni build."""
import contextvars
import functools
import json
import os
from pathlib import Path

import torch
from aiohttp import web
from comfy import model_base, model_management, samplers
from comfy.ldm.moss_image.model import MOSSImage
from comfy.ldm.qwen_image21.model import Attention
from omni_xpu_kernel import kitchen
from server import PromptServer

from . import memory as jr_memory
from . import yue2_adapter

yue2_adapter.install()

ROOT = Path('/jr')
MODELS = {'krea2': model_base.Krea2, 'moss': model_base.MOSSImage,
          'qwen-image-2.1': model_base.QwenImage21, 'anima': model_base.Anima,
          'minimax-h3-image': model_base.MiniMaxH3Image}
POLICY = {'krea2': 'omni', 'moss': 'situ-512', 'qwen-image-2.1': 'shared-qkv',
          'anima': 'stable-attention', 'minimax-h3-image': 'normal-vram'}
if os.environ.get('JR_RESIDENCY')=='dynamic':
    POLICY['minimax-h3-image']='dynamic-vram'
state = dict(phase='idle', sampling_model=None, last_sampled_model=None)
counts = {'moss_situ': 0}
moss_sampling = contextvars.ContextVar('moss_sampling', default=False)
moss_forward = contextvars.ContextVar('moss_forward', default=False)


def install_dispatch():
    if os.environ['JR_MOSS_WORKGROUP'] != '512':
        raise RuntimeError('RC2 expects the validated SiTU 512 binary')
    torch.ops.load_library('/jr/validated-moss.so')
    select = torch.ops.jr_moss_wg512.run
    upstream = kitchen.gated_quantize_int8
    max_rows = int(os.environ.get('JR_MOSS_MAX_ROWS', '0'))

    @functools.wraps(upstream)
    def dispatch(input, input_act, group_size=0):
        if (moss_forward.get() and input.device.type == 'xpu' and input.dtype == torch.bfloat16
                and input.is_contiguous() and input.ndim == 3 and input.shape[0] == 1
                and input.shape[-1] == 16384 and (input.shape[1] == 4147 or 0 < input.shape[1] <= max_rows)
                and input_act == 'situ' and group_size == 256):
            result = select(input, input_act, group_size)
            counts['moss_situ'] += 1
            return result
        return upstream(input, input_act, group_size)

    original = MOSSImage.forward

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        token = moss_forward.set(moss_sampling.get())
        try:
            return original(self, *args, **kwargs)
        finally:
            moss_forward.reset(token)

    kitchen.gated_quantize_int8 = dispatch
    MOSSImage.forward = forward


def counters():
    project = Attention.forward.__globals__.get('_omnixpu_project_qkv')
    return {**counts, 'qwen_shared': project.__globals__['_stats']['shared_calls'] if project else None}


def install_observer():
    original = samplers.CFGGuider.sample

    @functools.wraps(original)
    def sample(self, *args, **kwargs):
        base = self.model_patcher.model
        family = next((k for k, cls in MODELS.items() if type(base) is cls), 'other')
        dit = getattr(base, 'diffusion_model', None)
        has_convrot = family in MODELS and isinstance(dit, torch.nn.Module) and any(
            getattr(layer, 'quant_format', None) == 'int8_tensorwise'
            and getattr(getattr(layer.weight, '_params', None), 'convrot', False)
            for layer in dit.modules() if hasattr(layer, 'weight'))
        state.update(phase='sampling', sampling_model=family, convrot=has_convrot,
                     switching_from=state['last_sampled_model'] if state['last_sampled_model'] != family else None)
        if family=='minimax-h3-image' and os.environ.get('JR_RESIDENCY')=='dynamic':
            state['h3_encoder_at_sampling']=jr_memory.release_h3_encoder()
        token = moss_sampling.set(family == 'moss' and has_convrot)
        before = counters()
        try:
            result = original(self, *args, **kwargs)
            after = counters()
            state.update(last_sampled_model=family, last_dispatch={
                k: after[k] - v if v is not None and after[k] is not None else None for k,v in before.items()},
                last_convrot=has_convrot)
            return result
        finally:
            moss_sampling.reset(token)
            state.update(phase='idle', sampling_model=None, switching_from=None)

    samplers.CFGGuider.sample = sample


install_dispatch()
install_observer()
routes = PromptServer.instance.routes
if os.environ.get('JR_RELEASE'):
    @web.middleware
    async def maintenance(request, handler):
        if (request.method == 'POST' and request.path.rstrip('/') in ('/prompt', '/api/prompt')
                and Path('/jr/runtime/draining').exists()):
            raise web.HTTPServiceUnavailable(text='ComfyUI 正在维护，稍后请重新提交。')
        return await handler(request)
    PromptServer.instance.app.middlewares.append(maintenance)


@routes.get('/jr/v1/models')
async def catalog(request):
    models = {}
    families = list(MODELS)
    if os.getenv('JR_YUE2_NATIVE_XPU') == '1':
        families.append('yue2')
    for family in families:
        cfg = json.loads((ROOT/'configs/models'/f'{family}.json').read_text())
        models[family] = dict(name=cfg['family'], checkpoint=cfg['checkpoint'],
                              lora=cfg['lora_test'], workflow='/jr/v1/workflows/'+family,
                              policy=yue2_adapter.status()['strategy'] if family == 'yue2' else POLICY[family], memory=jr_memory.runtime()['requested'])
    return web.json_response(models)


@routes.get('/jr/v1/workflows/{family}')
async def workflow(request):
    family = request.match_info['family']
    if family not in MODELS and not (family == 'yue2' and os.getenv('JR_YUE2_NATIVE_XPU') == '1'):
        raise web.HTTPNotFound()
    path = ROOT/'workflows'/family/'optimized.json'
    if not path.is_file():
        raise web.HTTPNotFound(text='Supply your own API-format workflow for this model.')
    return web.json_response(json.loads(path.read_text()))


@routes.get('/jr/v1/status')
async def status(request):
    running, queued = PromptServer.instance.prompt_queue.get_current_queue_volatile()
    resident = []
    for entry in list(model_management.current_loaded_models):
        patcher = entry.model
        if patcher is not None:
            resident.append(dict(component=type(patcher.model).__name__, device=str(entry.device),
                                 manager_loaded_bytes=entry.model_loaded_memory()))
    return web.json_response(dict(loaded_components=resident, runtime=os.environ.get('JR_RELEASE','rc2'), pci=os.environ['B60_PCI'], memory=jr_memory.runtime()['requested'], memory_runtime=jr_memory.runtime(),
                                  workflow_layer_sha256=os.environ.get('JR_COMPAT_LAYER'),
                                  running=[r[1] for r in running], pending=[r[1] for r in queued],
                                  observed=dict(state), counters=counters(), policies=POLICY, yue2=yue2_adapter.status()))


NODE_CLASS_MAPPINGS = {}

WEB_DIRECTORY = './web'
