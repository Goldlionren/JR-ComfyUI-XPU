"""Phase-local B60 graph for the deterministic, pinned YuE2 transformer body."""
from contextlib import contextmanager

import torch
from comfy.text_encoders.llama import FixedKV
from omni_xpu_kernel import int8


@contextmanager
def decode_graph(model, details):
    original = model.forward
    previous = vars(model).get('forward')
    graph = None
    captured = None
    inputs = None
    layers = None
    cache_storage = None
    seen = 0
    disabled = False
    details.update(graph_captures=0, graph_replays=0)
    if not callable(getattr(torch.xpu, 'XPUGraph', None)) or not callable(getattr(torch.xpu, 'graph', None)):
        details['graph_fallback'] = 'XPU graph API unavailable'
        yield
        return

    if details.get('graph_scope') == 'abc_prefix_14':
        from .yue2_prefix import prefix_graph
        with prefix_graph(model, details):
            yield
        return

    def forward(x, **kw):
        nonlocal graph, captured, inputs, layers, cache_storage, seen, disabled
        buffers = kw.get('decode_buffers')
        if disabled or buffers is None:
            return original(x, **kw)
        cache = kw['past_key_values']
        position = kw['position_ids']
        if graph is None:
            if (x is not None or kw['embeds'] is not buffers[0] or kw.get('attention_mask') is not None
                    or buffers[0].shape[0] not in (1, 2) or buffers[0].shape[1] != 1
                    or not cache or any(type(kv) is not FixedKV or kv.index <= 0
                    or kv.position is not cache[0].position or kv.seqlen is not cache[0].seqlen for kv in cache)):
                details['graph_fallback'] = 'unsupported decode inputs'
                disabled = True
                return original(x, **kw)
            seen += 1
            if seen <= 3:
                return original(x, **kw)
            inputs = buffers, position
            layers = tuple(cache)
            # Upstream returns a fresh list retaining the same FixedKV records.
            # Keep their storage alive through reset and reject a replaced tensor.
            cache_storage = tuple((kv.key, kv.value, kv.position, kv.seqlen) for kv in cache)
            indices = [kv.index for kv in layers]
            # Capture may execute kernels on some runtimes. All writes target the next
            # KV row, which the actual step fully overwrites before attention reads it.
            live = (buffers[0], cache[0].position, cache[0].seqlen)
            saved = [t.clone() for t in live]
            try:
                snap = int8.int8_cache_stats()
                visits = snap['hits'] + snap['misses']
                attention_before = details['native_attention_calls']
                candidate = torch.xpu.XPUGraph()
                with torch.xpu.graph(candidate):
                    captured = original(x, **kw)
                graph = candidate
                details['graph_captures'] += 1
                snap = int8.int8_cache_stats()
                details['captured_onednn_int8_primitive_visits'] = snap['hits'] + snap['misses'] - visits
                if attention_before is not None:
                    details['captured_native_attention_calls'] = details['native_attention_calls'] - attention_before
            except (RuntimeError, NotImplementedError) as error:
                disabled = True
                details['graph_fallback'] = str(error)[:400]
            finally:
                torch.xpu.synchronize(position.device)
                for t, value in zip(live, saved):
                    t.copy_(value)
                for kv, index in zip(layers, indices):
                    kv.index = index
            if disabled:
                return original(x, **kw)
        if (inputs[0] is not buffers or inputs[1] is not position or x is not None
                or kw.get('attention_mask') is not None or kw['embeds'] is not buffers[0]
                or len(cache) != len(layers) or any(a is not b or a.key is not key or a.value is not value
                    or a.position is not pos or a.seqlen is not length
                    for a,b,(key,value,pos,length) in zip(cache,layers,cache_storage))):
            disabled = True
            details['graph_fallback'] = 'decode buffers changed'
            return original(x, **kw)
        graph.replay()
        for kv in layers:
            kv.advance(1)
        details['graph_replays'] += 1
        return captured

    model.forward = forward
    try:
        yield
    finally:
        if previous is None:
            del model.forward
        else:
            model.forward = previous
        if graph is not None:
            torch.xpu.synchronize()
            graph.reset()
