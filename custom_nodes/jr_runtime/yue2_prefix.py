"""Capture a contiguous prefix of YuE2 blocks; let upstream advance each KV and run the tail."""
from contextlib import contextmanager, ExitStack
import torch
from comfy.text_encoders.llama import FixedKV
from omni_xpu_kernel import int8


@contextmanager
def prefix_graph(model, details):
    blocks = list(model.layers[:14])
    forwards = [block.forward for block in blocks]
    original = model.forward
    graph = None
    cache = None
    saved_bindings = None
    seen = 0
    skip = False
    failed = False
    details.update(graph_captures=0, graph_replays=0)

    def generate(x, **kw):
        nonlocal cache,skip
        skip = False
        caches = kw.get('past_key_values')
        cache = caches if (kw.get('decode_buffers') is not None and x is None and
                kw.get('attention_mask') is None and kw['embeds'] is kw['decode_buffers'][0] and
                kw['embeds'].shape[:2] == (1,1) and caches and len(caches)>=len(blocks) and
                all(type(kv) is FixedKV and kv.index>0 and kv.position is caches[0].position
                    and kv.seqlen is caches[0].seqlen for kv in caches)) else None
        return original(x, **kw)

    def first(*args, **kw):
        nonlocal graph,saved_bindings,seen,skip,failed
        if cache is None or failed or args:
            return forwards[0](*args,**kw)
        x = kw['x']
        rotary = kw['freqs_cis']
        if graph is None:
            seen += 1
            if seen <= 3:
                return forwards[0](**kw)
            saved_bindings = x, rotary, [(kv,kv.key,kv.value,kv.position,kv.seqlen) for kv in cache[:len(blocks)]]
            saved_x = x.clone()
            try:
                snap = int8.int8_cache_stats()
                before = snap['hits'] + snap['misses']
                attn_before = details['native_attention_calls']
                captured = torch.xpu.XPUGraph()
                with torch.xpu.graph(captured):
                    for fn,kv in zip(forwards,cache):
                        result,present = fn(**{**kw,'past_key_value':kv})
                        if present is not kv:
                            raise RuntimeError('unexpected FixedKV replacement')
                        x.copy_(result)
                graph = captured
                snap = int8.int8_cache_stats()
                details['captured_onednn_int8_primitive_visits'] = snap['hits'] + snap['misses'] - before
                if attn_before is not None:
                    details['captured_native_attention_calls'] = details['native_attention_calls']-attn_before
                details['graph_captures'] += 1
            except (RuntimeError,NotImplementedError) as exc:
                details['graph_fallback'] = str(exc)[:400]
                failed = True
            finally:
                torch.xpu.synchronize(x.device)
                x.copy_(saved_x)
            if failed:
                return forwards[0](**kw)
        sx,sr,bindings = saved_bindings
        if (x is not sx or rotary is not sr or kw['past_key_value'] is not cache[0]
                or any(c is not kv or kv.key is not k or kv.value is not v or kv.position is not p or kv.seqlen is not s
                       for c,(kv,k,v,p,s) in zip(cache,bindings))):
            details['graph_fallback'] = 'prefix buffer changed'
            failed = True
            return forwards[0](**kw)
        graph.replay()
        skip = True
        details['graph_replays'] += 1
        return x,cache[0]

    def later(fn):
        def block(*args,**kw):
            if skip:
                return kw['x'],kw['past_key_value']
            return fn(*args,**kw)
        return block

    def install(stack, module, fn):
        previous = vars(module).get('forward')
        if previous is None:
            stack.callback(delattr,module,'forward')
        else:
            stack.callback(setattr,module,'forward',previous)
        module.forward = fn

    try:
        with ExitStack() as restore:
            install(restore,model,generate)
            install(restore,blocks[0],first)
            for block,fn in zip(blocks[1:],forwards[1:]):
                install(restore,block,later(fn))
            yield
    finally:
        if graph is not None:
            torch.xpu.synchronize()
            graph.reset()
