"""Single-step observer for the isolated Krea2 LoRA diagnostic worker."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from comfy import model_base


def rms(x):
    return x.float().square().mean().sqrt().item()


def check(layer, inputs, actual):
    hook = getattr(layer.forward, '__self__', None)
    if not hasattr(hook, 'adapter'):
        raise RuntimeError('Layer has no active bypass adapter')
    weight = layer.weight
    adapter = hook.adapter
    x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])[:16].contiguous()
    up, down, alpha, mid, dora, _ = adapter.weights
    if mid is not None or dora is not None:
        raise ValueError('Unexpected person adapter type')
    strength = adapter.multiplier
    scale = strength * (float(alpha) / down.shape[0] if alpha is not None else 1.)
    base = hook.original_forward(x)
    replay = layer.forward(x)
    residual = adapter.h(x, base)
    expect = F.linear(F.linear(x.float(), down.float()), up.float()) * scale
    expected_rounded = base + residual
    actual_rows = actual.detach().reshape(-1, actual.shape[-1])[:len(x)]
    w = weight.dequantize() if hasattr(weight, '_qdata') else weight
    # DynamicVRAM can retain this reference weight on the host. Move the 16 diagnostic
    # rows to its device, keeping the sampling layer and its native forward untouched.
    reference_input = x.to(device=w.device, dtype=torch.float32)
    bias = layer.bias.to(device=w.device, dtype=torch.float32) if layer.bias is not None else None
    ref_base = F.linear(reference_input, w.float(), bias).to(x.device)
    # Same shape for base and patched replay. Full sampling uses a different GEMM shape.
    row = dict(adapter=type(adapter).__name__, reference_device=str(w.device), strength=strength, rank=down.shape[0],
               layout=type(weight).__name__, storage=str(getattr(weight,'_qdata',weight).dtype),
               convrot=getattr(getattr(weight,'_params',None),'convrot',False),
               compute=str(x.dtype), input_shape=list(inputs[0].shape), finite=all(
                   bool(t.isfinite().all()) for t in (actual_rows,base,replay,residual,expect,ref_base)),
               base_rms=rms(base), actual_rms=rms(actual_rows), residual_rms=rms(residual),
               fp32_residual_rms=rms(expect), residual_relative_rmse=rms(residual-expect)/max(rms(expect),1e-12),
               forward_add_max_abs=(replay-expected_rounded).abs().max().item(),
               actual_vs_replay_rmse=rms(actual_rows-replay), omitted_residual_rmse=rms(replay-base),
               double_residual_rmse=rms(replay-(base+2*residual)), base_vs_fp32_rel=rms(base-ref_base)/rms(ref_base),
               combined_vs_fp32_rel=rms(replay-(ref_base+expect))/rms(ref_base+expect))
    if not row['finite'] or row['residual_rms']<=0 or row['residual_relative_rmse']>.03 or row['forward_add_max_abs']!=0:
        raise ValueError(f'LoRA forward reference check failed: {row}')
    return row


class JRKreaPersonProbe:
    CATEGORY='JR/diagnostics'
    RETURN_TYPES=('MODEL',)
    FUNCTION='observe'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('MODEL',)}}

    def observe(self, model):
        if not isinstance(model.model,model_base.Krea2):
            raise ValueError('Expected Krea2')
        m=model.clone()
        previous=m.model_options.get('model_function_wrapper')
        diffusion=m.model.diffusion_model
        seen={}
        def call(fn,args):
            def forward():
                if previous:
                    return previous(fn,args)
                return fn(args['input'], args['timestep'], **args['c'])
            if seen:
                return forward()
            handles=[]
            counts={}
            def record(name, layer, inputs, out):
                counts[name]=counts.get(name,0)+1
                if name in ('blocks.0.attn.wq','blocks.0.mlp.gate','blocks.0.mlp.down') and name not in seen:
                    seen[name]=check(layer,inputs,out)
            import functools
            for name, layer in diffusion.named_modules():
                hook=getattr(layer.forward,'__self__',None)
                if hasattr(hook,'adapter'):
                    handles.append(layer.register_forward_hook(functools.partial(record,name)))
            try:
                print('JR_PERSON_FORWARD_BEGIN',flush=True)
                out=forward()
                torch.xpu.synchronize()
                print('JR_PERSON_FORWARD_END',flush=True)
                if len(seen)!=3 or len(counts)!=256:
                    raise ValueError(f'Incomplete forward coverage: {len(counts)} layers and {list(seen)} checks')
                path=Path('/jr/runtime/person-forward-'+str(seen['blocks.0.attn.wq']['strength'])+'.json')
                path.write_text(json.dumps(dict(layers=seen,actual_layer_calls=counts,
                    peak_allocated_bytes=torch.xpu.max_memory_allocated(),
                    peak_reserved_bytes=torch.xpu.max_memory_reserved()),indent=2)+'\n')
                return out
            finally:
                for handle in handles:handle.remove()
        m.set_model_unet_function_wrapper(call)
        return (m,)
