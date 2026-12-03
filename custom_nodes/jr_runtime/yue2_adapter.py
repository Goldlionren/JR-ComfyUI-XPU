"""Keep the official YuE2 AR projections pinned for one generation phase."""
import contextlib
from contextvars import ContextVar
import functools
import hashlib
import json
from importlib import metadata
import inspect
import logging
import os
from pathlib import Path
import sys
import threading
import time

import torch

log = logging.getLogger(__name__)
_active = ContextVar('jr_yue2_phase', default=None)
_model_lock = threading.RLock()
_stats_lock = threading.Lock()
_dispatch_monitor = None
_state = {
    'strategy': 'disabled', 'phases': {}, 'resident_phases': 0, 'fallback_phases': 0,
    'int8_gemm_calls': None, 'native_attention_calls': None, 'fallback_calls': None,
    'fallback_counter_scope': 'AR Omni reference INT8 matmul returns and full tensorwise INT8 dequantizations',
    'dispatch_counter_scope': 'completed AR phases including prefill; oneDNN INT8 primitive lookups and native FixedKV attention returns',
}


def status():
    with _stats_lock:
        return {**_state, 'phases': dict(_state['phases'])}


def _start_dispatch_monitor():
    # Python 3.12 local events apply only to the existing native operator wrapper.
    # Leave debugger, coverage and profiler reservations alone.
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout
    from omni_xpu_kernel import kitchen
    from omni_xpu_kernel.int8 import _reference
    fn = inspect.unwrap(kitchen.decode_attention)
    if not hasattr(sys, 'monitoring') or fn.__name__ != 'decode_attention':
        return None
    codes = {inspect.unwrap(fn).__code__: 'fallback_calls' for fn in (
        _reference.mm_int8, _reference.int8_linear, _reference.int8_linear_prequantized,
        _reference.int8_linear_shared_input, TensorWiseINT8Layout.dequantize)}
    codes[fn.__code__] = 'native_attention_calls'
    monitor = sys.monitoring
    for slot in (3, 4):
        try:
            monitor.use_tool_id(slot, 'jr_yue2_dispatch')
        except ValueError:
            continue
        def returned(code, offset, result):
            current = _active.get()
            if current is not None and result is not None:
                current[codes[code]] += 1
        try:
            monitor.register_callback(slot, monitor.events.PY_RETURN, returned)
            return slot, codes
        except (ValueError, RuntimeError):
            monitor.register_callback(slot, monitor.events.PY_RETURN, None)
            monitor.free_tool_id(slot)
            return None
    return None


def _primitive_count():
    from omni_xpu_kernel import int8
    snapshot = int8.int8_cache_stats()
    return snapshot['hits'] + snapshot['misses']


def _generate_resident(te, prefix, max_tokens, dtype, kw, run, details):
    import comfy.model_management as mm
    import comfy.model_prefetch as pf

    model = te.model
    config = te.config
    if tuple(getattr(config, key, None) for key in (
            'num_hidden_layers', 'hidden_size', 'intermediate_size', 'num_attention_heads',
            'num_key_value_heads', 'head_dim', 'vocab_size')) != (28, 2048, 6144, 16, 8, 128, 184704):
        details['route'] = 'unsupported_model_shape'
        return run()
    device = torch.device(te.execution_device)
    if (device.type != 'xpu' or dtype != torch.bfloat16 or not model.prefetch_dynamic_vbars
            or not torch.xpu.get_device_name(device).endswith('B60 Graphics')
            or pf.malloc_graph_enabled(device) or torch.is_grad_enabled()):
        details['route'] = 'device_dtype_or_compiler'
        return run()
    with contextlib.ExitStack() as pins:
        groups = [(root, [s for s in root.modules() if hasattr(s, '_v')])
                  for root in (model.embed_tokens, *model.layers, model.lm_head)]
        modules = [s for _, items in groups for s in items]
        if (not modules or any(hasattr(s, '_prefetch') or getattr(s, 'weight_function', ())
                               or getattr(s, 'bias_function', ())
                               or getattr(s, 'weight_lowvram_function', None)
                               or getattr(s, 'bias_lowvram_function', None) for s in modules)
                or not all(getattr(getattr(layer.self_attn, 'qkv_proj', None), 'quant_format', '') == 'int8_tensorwise'
                           for layer in model.layers)):
            details['route'] = 'unsupported_weights'
            return run()
        length = max(len(prefix), len(kw.get('negative') or [])) + max_tokens
        batch = 1 if kw.get('cfg_scale', 1.0) == 1.0 else 2
        kv = batch * 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * length
        prefill = batch * (length * length + length * (3 * config.intermediate_size + 8 * config.hidden_size))
        required = 2 * (kv + prefill) + sum(s.weight.numel() * s.weight.element_size() for s in modules)
        if mm.get_free_memory(device) < required:
            details['route'] = 'memory_budget'
            return run()
        try:
            for root, items in groups:
                if not items:
                    continue
                pins.callback(pf.cleanup_prefetched_modules, root, items)
                try:
                    pf.pin_modules(items, device, dtype)
                except torch.OutOfMemoryError:
                    details['route'] = 'pin_memory_pressure'
                    break
                if any(s._prefetch['signature'] is None for s in items):
                    details['route'] = 'partial_residency'
                    break
            else:
                model.prefetch_dynamic_vbars = False
                pins.callback(setattr, model, 'prefetch_dynamic_vbars', True)
                details.update(route='resident', pinned_modules=len(modules))
                if os.getenv('JR_YUE2_XPU_DECODE_GRAPH') == '1':
                    from .yue2_decode import decode_graph
                    with decode_graph(model, details):
                        return run()
                return run()
        finally:
            # The normal dispatcher may recycle these VBAR slots once unpinned.
            torch.xpu.synchronize(device)
    return run()


def wrap_generate(original):
    @functools.wraps(original)
    def generate(self, prefix, seed, max_tokens, phase, dtype, **kw):
        def run():
            return original(self, prefix, seed, max_tokens, phase, dtype, **kw)
        with _model_lock:
            details = {'route': 'upstream', 'native_attention_calls': 0 if _dispatch_monitor else None,
                       'fallback_calls': 0 if _dispatch_monitor else None}
            if os.getenv('JR_YUE2_XPU_DECODE_GRAPH') == '1':
                details['graph_scope'] = 'abc_prefix_14' if phase == 'abc' else 'transformer_body'
            count_before = _primitive_count()
            token = _active.set(details)
            try:
                if _dispatch_monitor:
                    slot, codes = _dispatch_monitor
                    for code in codes:
                        sys.monitoring.set_local_events(slot, code, sys.monitoring.events.PY_RETURN)
                ids, truncated = _generate_resident(self, prefix, max_tokens, dtype, kw, run, details)
                details['int8_gemm_calls'] = _primitive_count() - count_before
                start = details.pop('prefill_end', None)
                duration = time.perf_counter() - start if start is not None else None
                row = dict(**details, emitted_tokens=len(ids), decode_seconds=duration,
                           emitted_tokens_per_second=len(ids)/duration if duration else None, truncated=truncated)
                with _stats_lock:
                    _state['phases'][phase] = row
                    for key in ('int8_gemm_calls', 'native_attention_calls', 'fallback_calls'):
                        if row[key] is not None:
                            _state[key] = (_state[key] or 0) + row[key]
                    _state['resident_phases' if details['route'] == 'resident' else 'fallback_phases'] += 1
                log.info('JR_YUE2_PHASE %s %s', phase, json.dumps(row))
                return ids, truncated
            finally:
                if _dispatch_monitor:
                    for code in codes:
                        sys.monitoring.set_local_events(slot, code, 0)
                _active.reset(token)
    generate._jr_yue2_wrap = wrap_generate
    return generate


def _install():
    if os.getenv('JR_YUE2_NATIVE_XPU') != '1':
        return
    manifest = json.loads(Path(__file__).with_name('yue2-manifest.json').read_text())
    try:
        if (torch.__version__ != manifest['torch']
                or any(metadata.version(pkg) != ver for pkg, ver in manifest['packages'].items())):
            _state['strategy'] = 'runtime_abi_changed'
            return
        from comfy import model_prefetch, ops
        from comfy.text_encoders import llama, yue2
    except (ImportError, metadata.PackageNotFoundError):
        _state['strategy'] = 'unsupported_runtime'
        return
    for module in (yue2, model_prefetch, ops, llama):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != manifest['source_sha256'][module.__name__]:
            _state['strategy'] = 'upstream_source_changed'
            log.warning('YuE2 adapter needs recertification for %s', module.__name__)
            return
    cls = yue2.YuE2TEModel
    if hasattr(cls._generate, '_jr_yue2_wrap'):
        return
    original = cls._prefill
    @functools.wraps(original)
    def prefill(self, *args, **kw):
        result = original(self, *args, **kw)
        details = _active.get()
        if details is not None:
            details['prefill_end'] = time.perf_counter()
        return result
    global _dispatch_monitor
    _primitive_count()
    _dispatch_monitor = _start_dispatch_monitor()
    cls._prefill = prefill
    cls._generate = wrap_generate(cls._generate)
    _state['strategy'] = 'phase_resident_int8'
    _state['decode_graph_requested'] = os.getenv('JR_YUE2_XPU_DECODE_GRAPH') == '1'
    _state['graph_counter_scope'] = 'graph_replays counts device graph submissions; INT8 and attention counters count host operator visits including capture, excluding replay internals'


def install():
    try:
        _install()
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        # An incompatible YuE2 component must not prevent the shared runtime from registering.
        _state['strategy'] = 'unsupported_runtime'
        log.warning('YuE2 native adapter unavailable: %s', exc)
