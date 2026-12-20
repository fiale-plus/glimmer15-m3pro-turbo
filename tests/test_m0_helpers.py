import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FormatGateTests(unittest.TestCase):
    def test_synthetic_gate_report(self):
        formatter = load_module("format_m0_gate", "tools/format_m0_gate.py")
        data = {"weighted": {str(m): {"round_ms": m * 10, "kernel_geometry": f"{m}x32"}
                              for m in (1, 8, 12, 16)}, "verdict": "pass"}
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "m0_gate.json", Path(tmp) / "m0_gate.md"
            source.write_text(json.dumps(data))
            formatter.main(["--in", str(source), "--out", str(output)])
            report = output.read_text()
        for expected in ("106.8", "138", "158", "168", "121", "194", "269", "272", "1x32", "16x32", "pass"):
            self.assertIn(expected, report)


class DflashFeatureTests(unittest.TestCase):
    def test_concatenates_five_taps(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX is unavailable")
        taps_module = load_module("dump_dflash_taps", "tools/dump_dflash_taps.py")
        taps = [mx.ones((1, 4, 16)) * i for i in range(5)]
        result = taps_module.build_dflash_features(taps)
        self.assertEqual(result.shape, (1, 4, 80))
        self.assertEqual(result.dtype, mx.float32)
        mx.eval(result)
        self.assertEqual(result[0, 0].tolist(), [float(i) for i in range(5) for _ in range(16)])


if __name__ == "__main__":
    unittest.main()
