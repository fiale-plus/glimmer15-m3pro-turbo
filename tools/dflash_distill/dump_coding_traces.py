#!/usr/bin/env python3
"""Capture G15T0001 coding traces or run the offline, CPU-only Recall@16 gate.

Capture uses one AR trace invocation per sequence and records a native first
draft on the same prefill for validation. Run it only when the Mac benchmark is idle.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# Clean-room tasks: not imported, translated, or templated from HumanEval+ or
# BFCL v3. Hold out entire task premises, not token windows from train prompts.
TASKS = (
    ('lease_queue', 'train', 'coding', 'Implement a TypeScript queue that rotates local preview-render leases. Each lease has a monotonic revision; stale acknowledgements must not release a newer lease. Return code and two tests.'),
    ('meter_rollover', 'train', 'debugging', 'A Rust museum meter decodes signed 12-bit deltas into a u16 cumulative counter. This line breaks on negative deltas: `count += delta as u16;`. Diagnose in debug/release and give a patch with rollover tests.'),
    ('kiln_slots', 'train', 'json', 'Emit only one JSON object with keys name and arguments. Call reserve_kiln_slots with room K-7, slots [12,14], and constraints containing max_celsius=930 and ramp_profile="slow overnight".'),
    ('garden_etag', 'train', 'repo_patch', 'Give a unified diff for file src/garden.ts containing `export const key = (bed: string, season: number) => bed + season;`. Replace ambiguous keys with an unambiguous representation and add a compact JSDoc migration note.'),
    ('clock_lanes', 'train', 'coding', 'Write a Go package for a planetarium playlist. Assign each cue to a projector lane, reject overlapping intervals on the same lane, and produce deterministic conflict messages even when input is shuffled.'),
    ('linen_cache', 'train', 'debugging', 'Debug a Kotlin cache in a laundry inventory app. Its mutable list is stored by reference and callers can mutate cached state after get or put. Give two small failing tests and a focused fix.'),
    ('rope_inventory', 'train', 'json', 'Return only a JSON tool call with name and arguments. Invoke inspect_stage_inventory for blue and silver rigging labels, exclude bay D, request exactly the length_mm and inspection_date fields and set dry_run=true.'),
    ('archive_badges', 'train', 'repo_patch', 'Create a git-style patch for pkg/badge.rb whose entire body is `def label(n)\n  "Archive #{n.strip}"\nend`. Handle nil and whitespace-only input using the literal "Archive (unknown)" without mutating n.'),
    ('tide_masks', 'val', 'coding', 'Write Swift code for a tide display that coalesces adjacent warning intervals only when severity and sensor IDs are equal. Define endpoint semantics and include XCTest cases for touching and nested intervals.'),
    ('ink_buckets', 'val', 'debugging', 'A C# print shop batches jobs into paper bins. `jobs.GroupBy(j => j.PaperCode).Select(g => g.First())` drops queued jobs. Replace it with deterministic, stable grouping and a regression using two jobs with identical paper codes.'),
    ('map_annotations', 'val', 'json', 'Return one JSON object with name and arguments, no markdown. Invoke map_annotation_import with source atlas-west, labels [(gate, visible), (stairs, hidden)], merge=false and preview containing format svg and dpi 144.'),
    ('parcel_locale', 'val', 'repo_patch', 'Give a unified diff for app/parcel.py whose content is `def slot(code):\n    return code.upper().replace(" ", "")\n`. Trim boundary whitespace but preserve interior spaces, and make the result Unicode case-insensitive using casefold.'),
)


def _graph():
    return importlib.import_module(f'{__package__ + "." if __package__ else ""}glimmer15_dflash2_torch')


def measure_recall16(model, traces, lm_head, *, embedding=None, block_size=8, recall_gate=0.85, selector_gap=0.05):
    """Diagnostics on all legal anchors; tau on the greedy verification rollout.

    Per-position selector accuracy uses its *own* predecessor, not the teacher.
    Tau counts accepted drafts (excluding the target bonus token) and advances
    by accepted+1, stopping at the end of each committed completion.
    """
    import numpy as np
    import torch
    graph = _graph()
    stable_topk, trace_forward = graph.stable_topk, graph.trace_forward

    k = block_size - 1
    count = np.zeros(k, dtype=np.int64)
    hits = np.zeros((3, k), dtype=np.int64)
    survival = np.zeros(k, dtype=np.int64)
    rounds = 0
    with torch.inference_mode(), model.evaluation_weights():
        for seq in traces:
            seq.validate(model.config)
            rollout = seq.prompt_len
            for a in range(seq.prompt_len, len(seq.tokens) - 1):
                logits, gate, tokens = trace_forward(model, seq, a, lm_head, embedding, block_size)
                values, ids = stable_topk(logits, model.config.top_k)
                selected = model.candidate_selector.walk(tokens[a:a+1], gate, ids, values)
                n = min(k, len(seq.tokens) - 1 - a)
                target = tokens[a+1:a+1+n]
                sel_match = selected[0, :n] == target
                count[:n] += 1
                results = torch.stack((logits[0, :n].argmax(-1) == target,
                                       (ids[0, :n] == target[:, None]).any(-1), sel_match))
                hits[:, :n] += results.cpu().numpy()
                if a == rollout:
                    accepted = int(sel_match.long().cumprod(0).sum().item())
                    survival[:accepted] += 1
                    rounds += 1
                    rollout += accepted + 1
    if not rounds:
        raise ValueError('no evaluable speculative rounds')
    names = ('top1_acc', 'recall@16', 'selector_top1_acc')
    aggregate = dict(zip(names, (hits.sum(axis=1) / count.sum()).tolist()))
    aggregate.update(tau_draft=float(survival.sum() / rounds), rounds=rounds,
                     positions=int(count.sum()), survival=(survival / rounds).tolist(), candidate_k=model.config.top_k,
                     per_position=[{'position': j+1, 'n': int(n), **dict(zip(names, (hits[:, j] / n).tolist() if n else [None]*3))}
                                   for j, n in enumerate(count)])
    recall, selector = aggregate['recall@16'], aggregate['selector_top1_acc']
    aggregate['astra_gate'] = ('selector first (1–2 CU)' if recall >= recall_gate and recall-selector >= selector_gap
                               else 'LoRA on fc+layers (3–10 CU)')
    return aggregate


def capture_one(args, task, prompt_ids):
    seq_id, split, _, _ = task
    ctx = len(prompt_ids) + args.max_tokens + 16
    base = [str(args.cli), '--model', str(args.target_dir), '--ctx', str(ctx), '--canonical-prefill']

    def run(ids, *opts):
        p = subprocess.run([*base, '--tokens', ','.join(map(str, ids)), *opts], check=True,
                           text=True, capture_output=True, timeout=args.timeout)
        return json.loads(p.stdout)

    parity = split == 'val' and not args.no_native_parity
    opts = ('--ar-trace-native-draft', '--assistant', str(args.assistant_dir)) if parity else ()
    with tempfile.TemporaryDirectory(prefix='g15-ar-') as tmp, ThreadPoolExecutor(max_workers=1) as worker:
        # Import the bundle code while the native CLI loads the target weights.
        pending = worker.submit(run, prompt_ids, '--max-tokens', str(args.max_tokens), '--spec-mode', 'none', '--dump-ar-trace', tmp, *opts)
        import numpy as np
        graph = _graph()
        Trace, calibrate_taps = graph.Trace, graph.calibrate_taps
        result = pending.result()
        generated = result['generated_ids']
        tokens = np.array([*prompt_ids, *generated], dtype='int32')
        directory = Path(tmp)
        taps = np.fromfile(directory/'taps.f16', '<f2').reshape(len(tokens), len(graph.TAPS), 6656)
        teachers = np.fromfile(directory/'top_ids.i32', '<i4').reshape(len(generated), 32)
        top = np.fromfile(directory/'top_logits.f32', '<f4').reshape(len(generated), 32)
        tails = np.fromfile(directory/'tail_mass.f32', '<f4')

    native = None
    if parity:
        native = np.array(result['first_draft_ids'], dtype='int32')
        if native.shape != (7,):
            raise ValueError(f'{seq_id}: native M=8 parity run returned no complete draft')
    # Keep validation taps in half for Step-0 parity. Calibrate other traces
    # in FP32 so the per-channel scales do not underflow in FP16.
    data, scale = calibrate_taps(taps.astype('float32')) if args.tap_dtype == 'int8' and native is None else (taps, None)
    trace = Trace(seq_id, split, tokens, len(prompt_ids), data, teachers, top, tails, scale, native)
    path = args.out_dir / f'{seq_id}.npz'
    trace.save(path, compress=False)
    print(f'{path}: {len(tokens)-len(prompt_ids)} committed generation tokens', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    sub.add_parser('prompts', help='list the clean-room prompts without touching a model')
    capture = sub.add_parser('capture', help='capture a single-pass native AR trace (Mac GPU)')
    diag = sub.add_parser('diagnose', help='offline CPU-only recall and empirical tau on existing bundles')
    io = sub.add_parser('extract-shared-io', help='copy just the packed shared embedding/head from target shards')
    target = Path.home() / 'Models/muse-glimmer-1.5-int4'
    assistant = Path(str(target) + '-assistant')
    capture.add_argument('--cli', type=Path, default=REPO/'build/glimmer15_cli')
    capture.add_argument('--target-dir', type=Path, default=target)
    capture.add_argument('--assistant-dir', type=Path, default=assistant)
    capture.add_argument('--out-dir', type=Path, required=True)
    capture.add_argument('--max-tokens', type=int, default=48)
    capture.add_argument('--timeout', type=float, default=120.)
    capture.add_argument('--tap-dtype', choices=('float16', 'int8'), default='int8')
    capture.add_argument('--seq-id', choices=[t[0] for t in TASKS], action='append')
    capture.add_argument('--no-native-parity', action='store_true')
    capture.add_argument('--allow-target-run', action='store_true', help='confirm that no benchmark is using the GPU')
    diag.add_argument('--traces', type=Path, nargs='+', required=True)
    diag.add_argument('--assistant-dir', type=Path, default=assistant)
    diag.add_argument('--shared-io', type=Path, required=True)
    diag.add_argument('--block-size', type=int, choices=range(2, 17), default=8)
    diag.add_argument('--recall-gate', type=float, default=.85)
    diag.add_argument('--selector-gap', type=float, default=.05)
    io.add_argument('--target-dir', type=Path, default=target)
    io.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.command == 'prompts':
        print(json.dumps([dict(zip(('seq_id', 'split', 'category', 'prompt'), t)) for t in TASKS], indent=2))
    elif args.command == 'capture':
        if not args.allow_target_run or args.max_tokens < 2 or not args.timeout > 0:
            ap.error('capture requires --allow-target-run, --max-tokens >= 2 and a positive --timeout')
        import sys
        from tokenizers import Tokenizer
        sys.path.insert(0, str(REPO/'tools'))  # local-only dependency; not used by the Colab trainer
        from glimmer_chat_helper import render_prompt
        tok = Tokenizer.from_file(str(args.target_dir/'tokenizer.json'))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for task in TASKS:
            if not args.seq_id or task[0] in args.seq_id:
                text = render_prompt([{'role': 'user', 'content': task[-1]}], reasoning_effort='low', model_dir=str(args.target_dir))
                ids = tok.encode(text, add_special_tokens=False).ids
                capture_one(args, task, ids)
    elif args.command == 'extract-shared-io':
        _graph().extract_shared_io(args.target_dir, args.out)
    else:
        if not 0 <= args.recall_gate <= 1 or not 0 <= args.selector_gap <= 1:
            ap.error('gate thresholds must be probabilities')
        graph = _graph()
        model = graph.DFlash2DraftModel.from_safetensors(args.assistant_dir/'model.safetensors')
        head = graph.SharedIO.load(args.shared_io, model.config)
        print(json.dumps(measure_recall16(model, (graph.Trace.load(p, model.config) for p in args.traces), head,
                                         block_size=args.block_size, recall_gate=args.recall_gate,
                                         selector_gap=args.selector_gap), indent=2))


if __name__ == '__main__':
    main()
