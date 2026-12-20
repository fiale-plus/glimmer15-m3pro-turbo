import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from tools import mlx_glimmer_oracle as oracle


def tiny_config(group_size=128):
    return {
        "quantization": {"bits": 4, "group_size": group_size, "mode": "affine"},
        "text_config": {
            "hidden_size": 256, "intermediate_size": 512, "vocab_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "layer_rope_theta": [500000.0] * 3 + [0.0],
            "sliding_window": 4,  # Exercise >1 complete window with short inputs.
            "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
        },
    }


class TestMuseGlimmerOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.random.seed(42)
        cls.model = oracle.MuseGlimmerTextModel(tiny_config())
        cls.tokens = mx.array([[1, 21, 33, 2, 19, 17, 7, 42, 16, 23]])
        # Match Track B storage, without opening any real checkpoint.
        cls.weights = {}
        cls.fp32_scales = {}
        for name, value in tree_flatten(cls.model.parameters()):
            if name.endswith((".biases", ".scales")):
                value = value.astype(mx.float16)
                cls.fp32_scales[name] = value.astype(mx.float32)
            elif "layernorm" in name:
                value = mx.linspace(-0.15, 0.15, 256).astype(mx.bfloat16)
            elif name.endswith(".norm.weight"):
                value = mx.linspace(0.65, 1.15, 256).astype(mx.bfloat16)
            cls.weights[name] = value
        cls.model.load_weights(list(cls.weights.items()))
        mx.eval(cls.model.parameters())

    def test_prefill_and_cached_decode(self):
        # Isolate cache/graph equivalence from different low-precision MLX kernels
        # for prefill vs decode: one FP16 ULP can cross a W4A8 rounding threshold.
        model = oracle.MuseGlimmerTextModel(tiny_config())
        model.load_weights(list((self.weights | self.fp32_scales).items()))
        for mode in ("w4a16", "w4a8"):
            with self.subTest(mode=mode), patch.object(model, "act_quant", mode):
                full = model(self.tokens)
                self.assertEqual(full.shape, (1, 10, 128))
                self.assertEqual(full.dtype, mx.float32)
                cache = model.new_cache()
                # Multi-token cached prefill too, after local KV has started evicting.
                parts = []
                for start, end in ((0, 5), (5, 6), (6, 8), (8, 9), (9, 10)):
                    parts.append(model(self.tokens[:, start:end], cache))
                    mx.eval(parts[-1], cache.layers)
                    self.assertEqual(cache.offset, end)
                    for i, (k, v) in enumerate(cache.layers):
                        length = min(end, 4) if i < 3 else end
                        self.assertEqual(k.shape, (1, 2, length, 64))
                        self.assertEqual(v.shape, k.shape)
                got = mx.concatenate(parts, axis=1)
                self.assertLess(mx.max(mx.abs(got - full)).item(), 1e-3)

    def test_local_window_includes_current_token(self):
        mask = oracle.attention_mask(offset=6, length=3, past=3, window=4)
        np.testing.assert_array_equal(np.array(mask), [
            [1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 1],
        ])
        text = self.model.model.language_model
        # Change only a position outside this layer's window. Test standalone
        # attention: multiple layers can propagate information farther than one window.
        x = mx.random.normal((1, 5, 256)).astype(mx.float16)
        changed = mx.concatenate((-x[:, :1], x[:, 1:]), axis=1)
        for index, layer in enumerate(text.layers):
            a = layer.self_attn
            original, _ = a(x, lambda x: x, 0, None)
            modified, _ = a(changed, lambda x: x, 0, None)
            delta = mx.max(mx.abs(original[:, -1] - modified[:, -1])).item()
            if index < 3:
                self.assertEqual(delta, 0.0)
            else:
                self.assertGreater(delta, 1e-3)

    def test_rope_applied_only_on_local_layers(self):
        x = mx.random.normal((1, 3, 256)).astype(mx.float16)
        for index, layer in enumerate(self.model.model.language_model.layers):
            a = layer.self_attn
            _, (k0, v0) = a(x, lambda x: x, 0, None)
            _, (k7, v7) = a(x, lambda x: x, 7, None)
            np.testing.assert_array_equal(np.array(v0), np.array(v7))
            if index < 3:
                keys = a.k_proj(x).reshape(1, 3, 2, 64).transpose(0, 2, 1, 3)
                normalized = mx.fast.rms_norm(keys, None, 1e-5)
                expected = mx.fast.rope(normalized, 64, traditional=False, base=500000.0,
                                        scale=1.0, offset=7)
                np.testing.assert_array_equal(np.array(k7), np.array(expected))
                self.assertGreater(mx.max(mx.abs(k7 - k0)).item(), 0.1)
            else:
                np.testing.assert_array_equal(np.array(k0), np.array(k7))

    def test_fake_quant_formula_with_ties_fp16_rounding_and_floor(self):
        x = np.array([
            [127, 2.5, 1.5, -2.5, -1.5, 0.5],
            [0.31, 0.0781, -0.0841, 0.1512, -0.311, 0],
            [2**-31, 2**-25, 3 * 2**-25, -2**-26, 0, -2**-24],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.float32)
        scale = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True) / 127, 2**-24)
        scale = scale.astype(np.float16).astype(np.float32)
        expected = np.clip(np.rint(x / scale), -127, 127) * scale
        np.testing.assert_array_equal(np.array(oracle.fake_quant_int8(mx.array(x))), expected)
        y = mx.array(x, dtype=mx.float16)
        self.assertEqual(oracle.fake_quant_int8(y).dtype, y.dtype)

    def test_activation_quant_sites(self):
        x = self.tokens[:, :3]
        with patch.object(self.model, "act_quant", "w4a8"):
            with patch.object(oracle, "fake_quant_int8", wraps=oracle.fake_quant_int8) as qdq:
                quantized = self.model(x)
        expected_widths = [256, 256, 256, 512] * 4 + [256]
        self.assertEqual([call.args[0].shape[-1] for call in qdq.call_args_list], expected_widths)
        self.assertGreater(mx.max(mx.abs(quantized - self.model(x))).item(), 1e-4)

    def test_output_multiplier_precedes_softcap(self):
        raw = mx.array([-1e5, -30.0, 0, 30.0, 1e5])
        multiplier, cap = self.model.output_multiplier, self.model.softcap
        got = oracle.apply_logit_transform(raw, multiplier, cap)
        expected = cap * np.tanh(np.array(raw) * multiplier / cap)
        np.testing.assert_allclose(np.array(got), expected, atol=2e-6)
        self.assertLessEqual(mx.max(mx.abs(got)).item(), cap)

    def test_cli_dump_golden_and_greedy_from_synthetic_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokens = self.tokens[:, :5]
            for suffix, group_size in ((".npz", 128), (".safetensors", 64)):
                with self.subTest(suffix=suffix, group_size=group_size):
                    # Synthetic Track B index and shards, preserving the grid at gs=64.
                    (root / "config.json").write_text(json.dumps(tiny_config(group_size)))
                    weights = list(self.weights.items())
                    weight_map = {}
                    for i in range(2):
                        shard = f"model-{i}.safetensors"
                        tensors = {
                            name: mx.contiguous(mx.repeat(value, 2, axis=-1))
                            if group_size == 64 and name.endswith((".biases", ".scales")) else value
                            for name, value in weights[i::2]
                        }
                        mx.save_safetensors(str(root / shard), tensors)
                        weight_map.update(dict.fromkeys(tensors, shard))
                    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
                    path = root / ("golden" + suffix)
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        oracle.main(["--model", tmp, "--tokens", "1,21,33,2,19",
                                     "--max-tokens", "2", "--dump-golden", str(path)])
                    ids = json.loads(stdout.getvalue())["generated_ids"]
                    self.assertEqual(len(ids), 2)
                    data = mx.load(str(path))
                    self.assertEqual(set(data), {
                        "input_ids", "layer_0_hidden", "layer_1_hidden", "layer_3_hidden",
                        "final_hidden", "final_logits", "top64_logits", "top64_token_ids",
                    })
                    np.testing.assert_array_equal(np.array(data["input_ids"]), np.array(tokens))
                    for key in ("layer_0_hidden", "layer_1_hidden", "layer_3_hidden", "final_hidden"):
                        self.assertEqual(data[key].shape, (1, 5, 256))
                        self.assertEqual(data[key].dtype, mx.float32)
                    final = np.array(data["final_logits"])
                    top = np.array(data["top64_logits"])
                    top_ids = np.array(data["top64_token_ids"])
                    self.assertEqual(final.shape, (1, 128))
                    self.assertEqual(final.dtype, np.float32)
                    self.assertEqual(top.shape, (1, 64))
                    np.testing.assert_array_equal(top, np.take_along_axis(final, top_ids, axis=1))
                    np.testing.assert_array_equal(top, np.sort(final, axis=1)[:, -64:][:, ::-1])
                    np.testing.assert_allclose(final, np.array(self.model(tokens)[:, -1]), atol=1e-3)
                    self.assertEqual(ids[0], int(top_ids[0, 0]))
                    extended = mx.concatenate((tokens, mx.array([[ids[0]]])), axis=1)
                    self.assertEqual(ids[1], mx.argmax(self.model(extended)[0, -1]).item())


if __name__ == "__main__":
    unittest.main()
