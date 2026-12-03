"""Verify the graph ABI fallback and mutable state restoration without a GPU."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class Value:
    shape = (1,1,2048)
    device = 'xpu'

    def __init__(self,n):
        self.n = n

    def clone(self):
        return Value(self.n)

    def copy_(self,other):
        self.n = other.n


class Cache:
    def __init__(self):
        self.key, self.value = Value(0), Value(0)
        self.position = Value(4)
        self.seqlen = Value(5)
        self.index = 5

    def advance(self,n):
        self.index += n


class FakeModel:
    def forward(self, x, **kw):
        kv, = kw['past_key_values']
        kv.position.copy_(kv.seqlen)
        kv.seqlen.n += 1
        kv.advance(1)
        kw['embeds'].n += 100
        if self.capture:
            raise RuntimeError('unsupported op')
        return kw['embeds'],None,[kv]


class CaptureFailure(unittest.TestCase):
    def test_fallback_rewinds_single_step_and_removes_instance_wrapper(self):
        model = FakeModel()
        model.capture = False
        class Recording:
            def __enter__(self):
                model.capture = True
            def __exit__(self,*exc):
                model.capture = False
        xpu = SimpleNamespace(XPUGraph=object,graph=lambda _:Recording(),synchronize=lambda *args:None)
        path = Path(__file__).resolve().parents[1]/'custom_nodes/jr_runtime/yue2_decode.py'
        spec = spec_from_file_location('test_yue2_graph_subject',path)
        m = module_from_spec(spec)
        with patch.dict(sys.modules, {'torch':SimpleNamespace(xpu=xpu),
                'comfy.text_encoders.llama':SimpleNamespace(FixedKV=Cache),
                'omni_xpu_kernel':SimpleNamespace(int8=SimpleNamespace(int8_cache_stats=lambda:{'hits':0,'misses':0}))}):
            spec.loader.exec_module(m)
        cache = Cache()
        embeds = Value(0)
        pos = Value(0)
        buffers = embeds,Value(0)
        details = dict(native_attention_calls=0)
        with m.decode_graph(model,details):
            for i in range(1,7):
                embeds.n = i
                model.forward(None,decode_buffers=buffers,embeds=embeds,position_ids=pos,past_key_values=[cache])
                self.assertEqual((cache.position.n,cache.seqlen.n,cache.index,embeds.n),(4+i,5+i,5+i,100+i))
        self.assertEqual(details['graph_replays'],0)
        self.assertIn('unsupported op',details['graph_fallback'])
        self.assertNotIn('forward',vars(model))


class UpgradeEvidence(unittest.TestCase):
    def test_qualification_rejects_an_enabled_graph_with_zero_replays(self):
        from types import ModuleType
        path = Path(__file__).resolve().parents[1]/'reference/scripts/production/upstream_yue2.py'
        spec = spec_from_file_location('test_yue2_qualification',path)
        module = module_from_spec(spec)
        release = ModuleType('release_profile')
        release.fingerprint = lambda graph: 'graph'
        with patch.dict(sys.modules,{'release_profile':release}):
            spec.loader.exec_module(module)
        row = {'status':{'status_str':'success','completed':True,'messages':[
            ['execution_cached',{'nodes':[]}]]},'prompt':[0,'id',{}],'outputs':{'33:14':{'text':['score']}}}
        policy = {'strategy':'phase_resident_int8','decode_graph_requested':True,'phases':{'abc':{
            'route':'resident','emitted_tokens':16,'fallback_calls':0,'int8_gemm_calls':1,
            'native_attention_calls':1,'emitted_tokens_per_second':1,'graph_captures':1,'graph_replays':0}}}
        with self.assertRaisesRegex(ValueError,'Missing native XPU graph replay for abc'):
            module.measure({},row,policy,Path('.'))


class PrefixFailure(unittest.TestCase):
    def test_late_capture_error_runs_all_eager_layers_once(self):
        recording = [False]
        class Layer:
            def __init__(self,index):
                self.index = index
            def forward(self,x,past_key_value,**kw):
                x.n += self.index + 1
                if recording[0] and self.index == 9:
                    raise RuntimeError('capture failed midway')
                return x,past_key_value
        class Model:
            def __init__(self):
                self.layers = [Layer(i) for i in range(28)]
            def forward(self,x,**kw):
                for layer,kv in zip(self.layers,kw['past_key_values']):
                    layer.forward(x=kw['embeds'],freqs_cis=kw['decode_buffers'][1],past_key_value=kv)
                    kv.advance(1)
                return kw['embeds']
        class Recording:
            def __enter__(self):
                recording[0] = True
            def __exit__(self,*args):
                recording[0] = False
        xpu = SimpleNamespace(XPUGraph=object,graph=lambda _:Recording(),synchronize=lambda *a:None)
        path = Path(__file__).resolve().parents[1]/'custom_nodes/jr_runtime/yue2_prefix.py'
        spec = spec_from_file_location('test_yue2_prefix_subject',path)
        m = module_from_spec(spec)
        with patch.dict(sys.modules,{'torch':SimpleNamespace(xpu=xpu),
                'comfy.text_encoders.llama':SimpleNamespace(FixedKV=Cache),
                'omni_xpu_kernel':SimpleNamespace(int8=SimpleNamespace(int8_cache_stats=lambda:{'hits':0,'misses':0}))}):
            spec.loader.exec_module(m)
        model = Model()
        x = Value(0)
        buffers = x, Value(0)
        caches = [Cache() for _ in model.layers]
        for kv in caches:
            kv.position,kv.seqlen = caches[0].position,caches[0].seqlen
        details={'native_attention_calls':0}
        with m.prefix_graph(model,details):
            for i in range(6):
                x.n = i
                out = model.forward(None,embeds=x,past_key_values=caches,decode_buffers=buffers)
                self.assertEqual(out.n,i+sum(range(1,29)))
                self.assertTrue(all(kv.index==6+i for kv in caches))
        self.assertEqual(details['graph_replays'],0)
        self.assertIn('midway',details['graph_fallback'])
        self.assertTrue(all('forward' not in vars(layer) for layer in model.layers))
