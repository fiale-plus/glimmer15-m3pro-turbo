#!/usr/bin/env python3
"""Distill only the Glimmer assistant using frozen shared I/O and G15T0001 traces.

Requires native M=8 held-out Step-0 IDs. Select checkpoints by greedy rollout
acceptance, and write a drop-in packed checkpoint only for held-out Δτ >= 0.15.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

if __package__:
    from .dump_coding_traces import _graph, measure_recall16
else:
    from dump_coding_traces import _graph, measure_recall16

GAIN_FLOOR = 0.15
M = 8


def first_mismatch_weights(logits, targets, valid, pos_weights, boost=2.0):
    """Pavel's first-valid-raw-miss weighting, normalized per block."""
    weights = pos_weights.unsqueeze(0) * valid
    if boost != 1.0:
        mismatch = logits.detach().argmax(dim=-1).ne(targets) & valid
        first = mismatch & (mismatch.cumsum(dim=-1) == 1)
        weights = weights * (1.0 + (boost - 1.0) * first)
    return weights * (valid.sum(dim=-1, keepdim=True) / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12))


def block_loss(model, seq, anchor, lm_head, *, embedding=None, block_size=M, boost=2.):
    import torch
    from torch.nn import functional as F
    graph = _graph()
    logits, gate, tokens = graph.trace_forward(model, seq, anchor, lm_head, embedding, block_size)
    steps = torch.arange(1, block_size, device=tokens.device)
    pos = anchor + steps
    valid = (pos < len(tokens))[None]
    pos = pos.clamp(max=len(tokens) - 1)
    target = tokens[pos][None]
    weights = first_mismatch_weights(logits, target, valid, .85**(steps - 1), boost)
    selector = model.candidate_selector
    with torch.no_grad():
        cand_scores, cand_ids = graph.stable_topk(logits.detach(), model.config.top_k)
        selected = selector.walk(tokens[anchor:anchor+1], gate.detach(), cand_ids, cand_scores)
        matches = (selected == target) & valid
        before = F.pad(matches.long().cumprod(-1)[:, :-1], (1, 0), value=1)
        # Train through the first failing edge but retain signal behind it.
        weights *= .25 + .75 * before
    denom = weights.sum().clamp_min(1e-6)
    ce = F.cross_entropy(logits.transpose(1, 2), target, reduction='none')

    gen_idx = pos - seq.prompt_len
    ids = torch.as_tensor(seq.top_ids, dtype=torch.long, device=tokens.device)[gen_idx][None]
    top = torch.as_tensor(seq.top_logits, dtype=torch.float32, device=tokens.device)[gen_idx][None]
    tail = torch.as_tensor(seq.tail_mass, dtype=torch.float32, device=tokens.device)[gen_idx][None, :, None]
    teacher = torch.cat((top.softmax(-1) * (1 - tail), tail), -1)
    log_z = logits.logsumexp(-1, keepdim=True)
    top_log_p = logits.gather(-1, ids) - log_z
    # Include the single collapsed tail bin rather than renormalizing top-32.
    tail_log_p = logits.scatter(-1, ids, -torch.inf).logsumexp(-1, keepdim=True) - log_z
    kl = F.kl_div(torch.cat((top_log_p, tail_log_p), -1), teacher, reduction='none').sum(-1)

    present = (cand_ids == target[..., None]).any(-1)
    # The selector cannot fix a missing candidate; skip these positions (do not
    # train it on artificial injected edges nor count them as selector hits).
    gold_slot = (cand_ids == target[..., None]).long().argmax(-1)
    edges = selector.edge_scores(tokens[pos-1][None], gate, cand_ids)
    rerank = F.cross_entropy((cand_scores + edges).transpose(1, 2), gold_slot, reduction='none')
    sw = weights * present
    return (.65 * (ce * weights).sum() / denom + .35 * (kl * weights).sum() / denom
            + .35 * (rerank * sw).sum() / sw.sum().clamp_min(1e-6))


def step0_parity(model, paths, head):
    import torch
    graph = _graph()
    n = 0
    with torch.inference_mode(), model.evaluation_weights():
        for path in paths:
            seq = graph.Trace.load(path, model.config)
            if seq.native_first_draft is None:
                continue
            if len(seq.native_first_draft) != M - 1 or seq.tap_scale is not None:
                raise ValueError(f'{seq.seq_id}: expected native M=8 IDs and uncompressed-precision (FP16) taps')
            a = seq.prompt_len
            logits, gate, tokens = graph.trace_forward(model, seq, a, head, block_size=M)
            values, ids = graph.stable_topk(logits, model.config.top_k)
            got = model.candidate_selector.walk(tokens[a:a+1], gate, ids, values)[0].tolist()
            expected = seq.native_first_draft.tolist()
            if got != expected:
                raise RuntimeError(f'Step-0 native parity failed for {seq.seq_id}: {got} != {expected}')
            n += 1
    if not n:
        raise ValueError('Step-0 requires at least one held-out native M=8 parity record')
    return n


def split_paths(paths):
    import numpy as np
    magic = _graph().MAGIC
    split = {'train': [], 'val': []}
    seen, prompt_hashes = set(), set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            sid, name = data['seq_id'].item(), data['split'].item()
            prompt = data['tokens'][:data['prompt_len'].item()].astype('<i8').tobytes()
            digest = hashlib.sha256(prompt).digest()
            if data['magic'].item() != magic or name not in split or sid in seen or digest in prompt_hashes:
                raise ValueError(f'invalid trace header, duplicate ID or reused prompt: {path}')
            split[name].append(path)
            seen.add(sid)
            prompt_hashes.add(digest)
    if not all(split.values()):
        raise ValueError('need disjoint, nonempty train and val splits')
    return split['train'], split['val']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--traces', type=Path, nargs='+', required=True)
    ap.add_argument('--init-dir', type=Path, required=True)
    ap.add_argument('--shared-io', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--train-mode', choices=('selector', 'lora_qat', 'both'), default='lora_qat')
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--eval-every', type=int, default=25)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--first-mismatch-boost', type=float, default=2.)
    ap.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    ap.add_argument('--time-budget-s', type=float, default=1200.)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if (min(args.rank, args.steps, args.eval_every) < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.time_budget_s, args.first_mismatch_boost))
            or args.first_mismatch_boost < 1):
        ap.error('expected positive finite training arguments and first mismatch boost >= 1')

    import shutil
    import torch
    graph = _graph()
    DFlash2DraftModel, SharedIO, Trace = graph.DFlash2DraftModel, graph.SharedIO, graph.Trace

    start = time.monotonic()
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            raise RuntimeError('training requires Ampere-or-newer CUDA (L4 or A100 supported)')
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train, val = split_paths(args.traces)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir/'model.safetensors'
    summary_path = args.out_dir/'summary.json'
    if out.exists() or summary_path.exists():
        ap.error('use a fresh output directory (prior model or summary exists)')
    model = DFlash2DraftModel.from_safetensors(args.init_dir/'model.safetensors', device=device)
    head = SharedIO.load(args.shared_io, model.config, device)
    model.eval()

    def evaluate():
        return measure_recall16(model, (Trace.load(p, model.config) for p in val), head, block_size=M)

    reference_count = step0_parity(model, val, head)
    baseline = evaluate()
    model.configure_training(args.train_mode, args.rank)
    # Zero LoRA and BF16-requantized selector masters must be a no-op on the
    # exact native parity rows before any optimizer step.
    step0_parity(model, val, head)
    history = [{'step': 0, 'val_tau': baseline['tau_draft'], 'val_recall16': baseline['recall@16']}]
    print(json.dumps({'step0_native_parity_traces': reference_count, **history[0]}), flush=True)
    best, best_step, best_params = baseline, 0, None
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, foreach=False)
    order = []
    for step in range(1, args.steps+1):
        if time.monotonic() - start >= args.time_budget_s:
            break
        if not order:
            order = list(train)
            rng.shuffle(order)
        seq = Trace.load(order.pop(), model.config)
        anchor = rng.randrange(seq.prompt_len, len(seq.tokens)-1)
        optimizer.zero_grad(set_to_none=True)
        loss = block_loss(model, seq, anchor, head, boost=args.first_mismatch_boost)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable.values(), 1., error_if_nonfinite=True, foreach=False)
        optimizer.step()
        loss_value = loss.item()
        del loss
        if step % args.eval_every == 0 or step == args.steps:
            if time.monotonic() - start >= args.time_budget_s:
                break
            optimizer.zero_grad(set_to_none=True)
            current = evaluate()
            record = {'step': step, 'val_tau': current['tau_draft'], 'val_recall16': current['recall@16'], 'loss': loss_value}
            history.append(record)
            print(json.dumps(record), flush=True)
            if current['tau_draft'] > best['tau_draft']:
                best, best_step = current, step
                if best['tau_draft'] - baseline['tau_draft'] + 1e-12 >= GAIN_FLOOR:
                    best_params = {k: v.detach().to(device='cpu', copy=True) for k, v in trainable.items()}

    gain = best['tau_draft'] - baseline['tau_draft']
    digest = None
    if best_params is not None:
        with torch.no_grad():
            for k, p in trainable.items():
                p.copy_(best_params[k])
            model.export_safetensors(out)
        for name in ('config.json', 'packed_quant_config.json'):
            shutil.copyfile(args.init_dir/name, args.out_dir/name)
        with out.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
    summary = dict(exported=digest is not None, step0_native_parity_traces=reference_count, best_step=best_step,
                   base=baseline, best=best, delta_tau=gain, history=history, model_sha256=digest,
                   model_bytes=out.stat().st_size if digest else 0)
    summary_path.write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({'delta_tau': gain, 'exported': summary['exported']}), flush=True)


if __name__ == '__main__':
    main()
