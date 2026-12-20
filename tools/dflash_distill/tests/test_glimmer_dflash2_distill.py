"""Synthetic CPU-only oracle; never opens a real checkpoint or invokes Colab."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab_distill_glimmer_dflash2 import block_loss, first_mismatch_weights, step0_parity
from dump_coding_traces import capture_one, measure_recall16
from glimmer15_dflash2_torch import (
    DFlash2DraftModel, DraftConfig, FractionalLinear, Trace, calibrate_taps,
    fake_quant_fractional_q4_gs256_ste, pack_fractional_q4_gs256,
    stable_topk, trace_forward, unpack_fractional_q4_gs256,
)
import launch_colab_glimmer_dflash2 as launcher


torch.set_num_threads(1)


class PackedTests(unittest.TestCase):
    def test_nibbles_and_fp16_metadata_round_trip(self):
        p = torch.arange(256, dtype=torch.uint8).reshape(2, 128)
        s = torch.tensor([[.025], [.07]], dtype=torch.float16)
        z = torch.tensor([[-6.3125], [-8.75]], dtype=torch.float16)
        w = unpack_fractional_q4_gs256(p, s, z, dtype=torch.float32)
        self.assertEqual(w[0, 2].item(), ((1 + z[0, 0].float())*s[0, 0]).item())
        self.assertEqual(w[0, 3].item(), (z[0, 0].float()*s[0, 0]).item())
        self.assertTrue(torch.equal(unpack_fractional_q4_gs256(p, s, z), w.bfloat16()))
        for actual, expected in zip(pack_fractional_q4_gs256(w, s, z), (p, s, z)):
            self.assertTrue(torch.equal(actual, expected))
        v = (w + .004).requires_grad_()
        q = fake_quant_fractional_q4_gs256_ste(v, s, z)
        torch.testing.assert_close(q, unpack_fractional_q4_gs256(*pack_fractional_q4_gs256(v, s, z)).float())
        q.sum().backward()
        self.assertTrue(torch.equal(v.grad, torch.ones_like(v)))

    def test_stable_topk_boundary_and_selector_edge_ties(self):
        values, ids = stable_topk(torch.tensor([[0., 2., 2., 1., 2., 4.]]), 3)
        self.assertEqual(ids.tolist(), [[5, 1, 2]])
        self.assertEqual(values.tolist(), [[4., 2., 2.]])


class DraftTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        rng = np.random.default_rng(42)
        self.c = DraftConfig(hidden=256, inter=512, layers=2, q_heads=4, kv_heads=2, head_dim=64,
                             vocab=512, rank=32, top_k=4, tap_layers=(1, 13), mask_id=511, window=8)
        self.model = model = DFlash2DraftModel(self.c)
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, FractionalLinear):
                    m.weight_packed.random_(0, 256)
                    m.weight_scale.fill_(.008)
            sel = model.candidate_selector
            sel.predecessor_codebook.normal_(std=.03)
            sel.successor_codebook.normal_(std=.03)
        self.embedding = torch.randn(512, 256) * .4
        self.head = torch.randn(512, 256) * .08
        tokens = np.array([3, 5, 4, *([17] * 10)], dtype='int32')
        self.trace = Trace('toy', 'val', tokens, 3, rng.normal(size=(len(tokens), 2, 256)).astype('float16'),
                           np.tile(np.array([17, *range(30, 61)]), (10, 1)),
                           np.tile(np.linspace(4, -2, 32, dtype=np.float32), (10, 1)),
                           np.full(10, .06, dtype=np.float32))

    def forward(self, model=None):
        return trace_forward(model or self.model, self.trace, 3, self.head, self.embedding)[:2]

    def test_forward_recall_and_trace_serialization(self):
        logits, gate = self.forward()
        self.assertEqual(logits.shape, (1, 7, 512))
        self.assertEqual(gate.shape, (1, 7, 32))
        self.assertTrue(torch.isfinite(logits).all())
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'toy.npz'
            t = self.trace
            ref = t.taps.astype('float32')
            t.taps, t.tap_scale = calibrate_taps(ref)
            t.save(p)
            t = Trace.load(p, self.c)
            self.assertLessEqual(np.abs(t.tap_tensor(0, len(t.tokens), 'cpu').numpy() - ref).max(), t.tap_scale.max()/2 + 1e-6)
            # Target is always 17. Oracle head returns it on all legal rows.
            def oracle_head(h):
                logits = h.new_zeros((*h.shape[:-1], 512), dtype=torch.float32)
                logits[..., 17] = 50
                return logits
            metrics = measure_recall16(self.model, [t], oracle_head, embedding=self.embedding)
            for k in ('top1_acc', 'recall@16', 'selector_top1_acc'):
                self.assertEqual(metrics[k], 1.)
            self.assertEqual(metrics['rounds'], 2)
            self.assertEqual(metrics['per_position'][6]['n'], 3)
            self.assertEqual(metrics['tau_draft'], 4.)

    def test_selector_uses_actual_anchor_and_its_own_predecessor(self):
        s = self.model.candidate_selector
        with torch.no_grad():
            s.predecessor_codebook.zero_()
            s.successor_codebook.zero_()
            s.predecessor_codebook[9, 0] = 2
            s.predecessor_codebook[2, 0] = -2
            s.successor_codebook[2, 0] = 1
            s.successor_codebook[3, 0] = -1
        picked = s.walk(torch.tensor([9]), torch.ones(1, 2, 32), torch.tensor([[[1, 2], [4, 3]]]),
                        torch.tensor([[[1., 0.], [1., 0.]]]))
        self.assertEqual(picked.tolist(), [[2, 3]])

    def test_lora_repacks_and_two_steps_lower_loss(self):
        model = self.model
        base = self.forward()[0]
        model.configure_training('lora_qat', rank=16)
        torch.testing.assert_close(base, self.forward()[0], atol=0, rtol=0)
        parameters = [p for p in model.parameters() if p.requires_grad]
        losses = []
        for _ in range(2):
            loss = block_loss(model, self.trace, 3, self.head, embedding=self.embedding)
            losses.append(loss.item())
            loss.backward()
            del loss
            with torch.no_grad():
                for p in parameters:
                    p.add_(p.grad.sign(), alpha=-.007)
                    p.grad = None
        with torch.no_grad():
            losses.append(block_loss(model, self.trace, 3, self.head, embedding=self.embedding).item())
        self.assertGreater(losses[0], losses[1], losses)
        self.assertGreater(losses[1], losses[2], losses)
        with torch.no_grad(), tempfile.TemporaryDirectory() as td:
            before = self.forward()[0]
            original_scales = model.fc.weight_scale.clone()
            packed = model.fc.effective_packed()[0]
            self.assertFalse(torch.equal(packed, model.fc.weight_packed))
            p = Path(td)/'model.safetensors'
            model.export_safetensors(p)
            loaded = DFlash2DraftModel.from_safetensors(p, config=self.c)
            self.assertTrue(torch.equal(loaded.fc.weight_packed, packed))
            self.assertTrue(torch.equal(loaded.fc.weight_scale, original_scales))
            torch.testing.assert_close(self.forward(loaded)[0], before, atol=0, rtol=0)
            for m in model.modules():
                if isinstance(m, FractionalLinear):
                    m.merge_lora()
            torch.testing.assert_close(self.forward()[0], before, atol=0, rtol=0)

    def test_native_step0_parity_is_fail_closed(self):
        case = self
        class IO:
            embedding = case.embedding

            def __call__(self, h):
                return h.float() @ case.head.half().float().T

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'toy.npz'
            head = IO()
            self.trace.save(p)
            with self.assertRaisesRegex(ValueError, 'at least one'):
                step0_parity(self.model, [p], head)
            logits, gate, tokens = trace_forward(self.model, self.trace, 3, head)
            values, ids = stable_topk(logits, 4)
            self.trace.native_first_draft = self.model.candidate_selector.walk(tokens[3:4], gate, ids, values)[0].numpy()
            self.trace.save(p)
            self.assertEqual(step0_parity(self.model, [p], head), 1)
            self.trace.native_first_draft[0] = (self.trace.native_first_draft[0] + 1) % 512
            self.trace.save(p)
            with self.assertRaisesRegex(RuntimeError, 'parity failed'):
                step0_parity(self.model, [p], head)

    def test_selector_only_and_mismatch_weights(self):
        self.model.configure_training('selector')
        self.assertEqual({name for name, p in self.model.named_parameters() if p.requires_grad},
                         {'candidate_selector.hidden_projection.weight', 'candidate_selector.predecessor_codebook',
                          'candidate_selector.successor_codebook'})
        logits = torch.tensor([[[2., 0.], [0., 2.], [0., 2.], [0., 2.]]])
        weights = first_mismatch_weights(logits, torch.zeros((1, 4), dtype=torch.long),
                                         torch.tensor([[True, True, True, False]]), torch.ones(4))
        torch.testing.assert_close(weights, torch.tensor([[.75, 1.5, .75, 0.]]))


class CaptureTests(unittest.TestCase):
    def test_single_cli_invocation_with_eos_and_optional_native_draft(self):
        prompt, generated = [1, 2, 3], [50, 200008]
        native = list(range(60, 67))
        taps = np.zeros((5, 5, 6656), dtype='<f2')
        taps[-1] = 3  # The final EOS token still has its own tap row.
        ids = np.array([[token, *range(100, 131)] for token in generated], dtype='<i4')
        logits = np.tile(np.arange(32, 0, -1, dtype='<f4'), (2, 1))
        tail = np.array([.01, .02], dtype='<f4')

        def fake_cli(argv, **kwargs):
            self.assertEqual(argv[argv.index('--tokens')+1], '1,2,3')
            self.assertEqual(argv[argv.index('--spec-mode')+1], 'none')
            self.assertEqual('--ar-trace-native-draft' in argv, parity)
            directory = Path(argv[argv.index('--dump-ar-trace')+1])
            for name, array in [('taps.f16', taps), ('top_ids.i32', ids),
                                ('top_logits.f32', logits), ('tail_mass.f32', tail)]:
                array.tofile(directory/name)
            return SimpleNamespace(stdout=json.dumps({'generated_ids': generated, 'first_draft_ids': native if parity else []}))

        with tempfile.TemporaryDirectory() as td:
            args = SimpleNamespace(cli='glimmer15_cli', target_dir='target', assistant_dir='assistant',
                                   max_tokens=8, timeout=1, tap_dtype='int8', out_dir=Path(td))
            for parity in (True, False):
                args.no_native_parity = not parity
                with patch('dump_coding_traces.subprocess.run', side_effect=fake_cli) as cli:
                    capture_one(args, ('test', 'val', 'json', ''), prompt)
                cli.assert_called_once()
                t = Trace.load(Path(td)/'test.npz')
                np.testing.assert_array_equal(t.tokens, prompt + generated)
                np.testing.assert_array_equal(t.top_ids, ids)
                np.testing.assert_array_equal(t.top_logits, logits)
                np.testing.assert_array_equal(t.tail_mass, tail)
                if parity:
                    np.testing.assert_array_equal(t.native_first_draft, native)
                    np.testing.assert_array_equal(t.taps, taps)
                else:
                    self.assertIsNone(t.native_first_draft)
                    self.assertEqual(t.taps.dtype, np.dtype('int8'))
                    np.testing.assert_allclose(t.tap_tensor(0, len(t.tokens), 'cpu').numpy(), taps)


class BudgetTests(unittest.TestCase):
    def test_usage_strict_parser(self):
        usage = 'Current balance: 99.95 compute units\nUsage rate: 3.11/hr\nActive assignments: 1\n'
        self.assertEqual(launcher.parse_usage(usage), (99.95, 3.11, 1))
        for bad in (usage + usage, usage.replace('3.11', 'NaN'), usage.replace('assignments', 'sessions')):
            with self.assertRaises(launcher.AccountingError):
                launcher.parse_usage(bad)
        self.assertEqual(launcher.AUTO_GPUS, ('A100', 'L4'))

    def test_refuses_over_cap_and_plan_never_calls_cli(self):
        for cap in (10.01, float('inf'), float('nan'), 1):
            with self.assertRaises(ValueError):
                launcher.Budget(60, cap)
        self.assertEqual(launcher.Budget(60, 10.0).stop_cu, 9.0)
        with patch.object(launcher, 'cli', side_effect=AssertionError('unexpected Colab call')), contextlib.redirect_stdout(io.StringIO()) as out:
            with patch.object(sys, 'argv', ['launcher', '--traces', '/absent.npz', '--shared-io', '/absent.safetensors']):
                self.assertEqual(launcher.main(), 0)
        self.assertEqual(json.loads(out.getvalue())['max_cu'], 4.0)


if __name__ == '__main__':
    unittest.main()
