"""Exercise residency cleanup on paths that a healthy B60 run rarely takes."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class Residency(unittest.TestCase):
    def setUp(self):
        self.device = SimpleNamespace(type="xpu")
        self.torch = SimpleNamespace(device=lambda _: self.device, bfloat16="bf16",
            OutOfMemoryError=MemoryError, is_grad_enabled=lambda: False,
            xpu=SimpleNamespace(get_device_name=lambda _: "Intel B60 Graphics", synchronize=lambda _: None))
        comfy = ModuleType("comfy")
        comfy.model_management = SimpleNamespace(get_free_memory=lambda _: 2**35)
        self.pf = comfy.model_prefetch = SimpleNamespace(malloc_graph_enabled=lambda _: False,
            pin_modules=self.pin, cleanup_prefetched_modules=self.release)
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, {"torch": self.torch, "comfy": comfy,
            "comfy.model_management": comfy.model_management, "comfy.model_prefetch": self.pf}).start()
        path = Path(__file__).resolve().parents[1] / "custom_nodes/jr_runtime/yue2_adapter.py"
        spec = importlib.util.spec_from_file_location("test_adapter", path)
        self.adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.adapter)
        self.weights = [SimpleNamespace(_v=i, weight=SimpleNamespace(numel=lambda: 32, element_size=lambda: 1))
                        for i in range(3)]
        embed, block, head = (SimpleNamespace(modules=lambda s=s: [s]) for s in self.weights)
        block.self_attn = SimpleNamespace(qkv_proj=SimpleNamespace(quant_format="int8_tensorwise"))
        self.model = SimpleNamespace(embed_tokens=embed, layers=[block], lm_head=head, prefetch_dynamic_vbars=True)
        self.te = SimpleNamespace(model=self.model, execution_device="xpu:0", config=SimpleNamespace(
            num_hidden_layers=28, num_key_value_heads=8, head_dim=128, intermediate_size=6144,
            num_attention_heads=16, hidden_size=2048, vocab_size=184704))
        self.details = {}

    def pin(self, items, device, dtype):
        for s in items:
            s._prefetch = {"signature": 1}

    def release(self, root, items):
        for s in items:
            if hasattr(s, "_prefetch"):
                del s._prefetch

    def call(self, run):
        return self.adapter._generate_resident(self.te, [1], 4, self.torch.bfloat16, {}, run, self.details)

    def check_released(self):
        self.assertTrue(self.model.prefetch_dynamic_vbars)
        self.assertFalse(any(hasattr(s, "_prefetch") for s in self.weights))

    def test_resident_restored_on_cancel(self):
        def cancel():
            self.assertTrue(all(hasattr(s, "_prefetch") for s in self.weights))
            self.assertFalse(self.model.prefetch_dynamic_vbars)
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            self.call(cancel)
        self.check_released()

    def test_unverified_shape_retains_original_route(self):
        self.te.config.head_dim = 256
        self.call(self.check_released)
        self.assertEqual(self.details["route"], "unsupported_model_shape")

    def test_partial_pin_and_allocation_failure_fall_back_after_release(self):
        for route in ("partial_residency", "pin_memory_pressure"):
            with self.subTest(route=route):
                def incomplete(items, device, dtype):
                    self.pin(items, device, dtype)
                    if items[0] is self.weights[1]:
                        if route == "pin_memory_pressure":
                            raise MemoryError()
                        items[0]._prefetch["signature"] = None
                self.pf.pin_modules = incomplete
                self.call(self.check_released)
                self.assertEqual(self.details["route"], route)
