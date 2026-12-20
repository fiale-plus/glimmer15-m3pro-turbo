import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx

SPEC = importlib.util.spec_from_file_location("converter", Path(__file__).parents[1] / "tools/convert_qat_to_mlx.py")
c = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(c)

class ConverterTests(unittest.TestCase):
    def test_packing_order_and_parity(self):
        raw = mx.array([[0, 0xF1, 0x23, 0x45] * 32], dtype=mx.uint8)
        # Dyadic scale & offset: exact bit-for-bit equality in both f32 and bf16
        scales_exact = mx.ones((1, 1), dtype=mx.float16) * 0.125
        offsets_exact = mx.array([[-3.5]], dtype=mx.float16)
        for gs in (64, 128):
            packed = c.repack_u8_nibbles_to_mlx_u32(raw)
            decoded = mx.dequantize(packed, *c.replicate_gs256_to_mlx(scales_exact, offsets_exact, group_size=gs), group_size=gs, bits=4, mode="affine")
            expected = c.meta_exact_dequant_f32(raw, scales_exact, offsets_exact)
            self.assertTrue(bool(mx.all(decoded.astype(mx.float32) == expected).item()))
            m_exact = c.check_module_parity(raw, scales_exact, offsets_exact, group_size=gs)
            self.assertEqual(m_exact["max_abs_err_f32"], 0.0)
            self.assertEqual(m_exact["bf16_exact_frac"], 1.0)
        # Realistic non-dyadic scale & fractional offset: tiny fp16 rounding bound
        scales = mx.ones((1, 1), dtype=mx.float16) * 0.01
        offsets = mx.array([[-3.375]], dtype=mx.float16)
        m_real = c.check_module_parity(raw, scales, offsets, group_size=128)
        self.assertLess(m_real["max_abs_err_f32"], 2e-4)
        self.assertGreaterEqual(m_real["bf16_exact_frac"], 0.80)

    def test_vision_filter(self):
        for prefix in ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.", "vision_tower.", "vision_adapter.", "vision_projection."):
            self.assertTrue(c.is_vision_tensor(prefix + "weight"))
        self.assertFalse(c.is_vision_tensor("model.language_model.weight"))

    def test_conversion(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td)/"src", Path(td)/"dst"
            src.mkdir()
            raw = mx.array([[0, 0xF1, 0x23, 0x45] * 32], dtype=mx.uint8)
            tensors = {"model.language_model.x.weight_packed": raw, "model.language_model.x.weight_scale": mx.ones((1,1), dtype=mx.float16)*.01, "model.language_model.x.weight_offset": mx.zeros((1,1), dtype=mx.float16), "model.language_model.norm.weight": mx.ones((1,4), dtype=mx.bfloat16), "model.vision_projection.weight": mx.ones((1,4), dtype=mx.bfloat16)}
            mx.save_safetensors(str(src/"model-00001-of-00001.safetensors"), tensors)
            mapping = {k:"model-00001-of-00001.safetensors" for k in tensors}
            (src/"model.safetensors.index.json").write_text(json.dumps({"metadata":{},"weight_map":mapping}))
            (src/"config.json").write_text(json.dumps({"text_config":{"keep":1},"vision_config":{},"quantization_config":{"group_size":256}}))
            c.convert(src,dst)
            idx=json.loads((dst/"model.safetensors.index.json").read_text())
            self.assertNotIn("model.vision_projection.weight", idx["weight_map"])
            self.assertIn("model.language_model.x.weight", idx["weight_map"])
            self.assertGreater(idx["metadata"]["total_size"],0)
            cfg=json.loads((dst/"config.json").read_text())
            self.assertNotIn("vision_config",cfg); self.assertEqual(cfg["text_config"],{"keep":1})
            self.assertEqual(cfg["quantization"]["group_size"],128)

if __name__ == "__main__": unittest.main()
