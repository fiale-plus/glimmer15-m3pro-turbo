"""Track C M2 native Metal gate. Use --correctness-only for a shorter GPU run."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from test_m1_golden import csv, min_cosine

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TRACK = RESULTS / "track_a_sweep_20261219T082830_198505Z.json"
EOS = (200001, 200008)
# Independent MLX graph on the native tap rows, shared packed embedding/head,
# and a NumPy full-vocabulary top-k + greedy lattice. These are proposals,
# not verified/target tokens; a drafter that always rejects cannot pass this.
GOLDEN_FIRST_DRAFT = (19669, 200023, 10064, 262, 13940, 1023, 1632, 1251,
                      16483, 2736, 2513, 76, 30449, 290, 64114)
MODES = {
    "native_ar": (),
    "native_dflash_k7": ("--spec-mode", "dflash", "--draft-k", "7"),
    "native_dflash_k15": ("--spec-mode", "dflash", "--draft-k", "15"),
    "native_dflash_adaptive": ("--spec-mode", "dflash", "--draft-k", "adaptive"),
}


def run_cli(tokens, max_tokens, *flags):
    target = os.environ.get("GLIMMER_M1_MODEL")
    assistant = os.environ.get("GLIMMER_M2_ASSISTANT")
    binary = os.environ.get("GLIMMER_M1_CLI", str(ROOT / "build/glimmer15_cli"))
    cmd = [binary, "--tokens", csv(tokens), "--max-tokens", str(max_tokens),
           *(["--model", target] if target else []), *(["--assistant", assistant] if assistant else []),
           *map(str, flags)]
    result = json.loads(subprocess.check_output(cmd, cwd=ROOT, text=True, timeout=600))
    assert result["prompt_tokens"] == len(tokens)
    assert result["decode_steps"] == len(result["generated_ids"]) - (max_tokens > 0)
    assert result["n_accepted"] <= result["n_proposed"] <= result["n_drafted"]
    assert len(result["generated_ids"]) <= max_tokens
    assert not any(t in EOS for t in result["generated_ids"][:-1])
    return result


def track_inputs():
    baseline = json.loads(TRACK.read_text())
    # The archived sweep stores prompt hashes, not prompt IDs. `token_ids` in its
    # rows are completion IDs. The companion was regenerated with the same
    # llama-server /apply-template and /tokenize and measure_track_a.prepare_prompt.
    inputs = json.loads((RESULTS / "track_a_prompt_token_ids.json").read_text())["token_ids"]
    for arm in baseline["arms"]:
        for row in [*arm["rows"], arm["warmup"]]:
            tokens = inputs[row["id"]]
            assert hashlib.sha256(json.dumps(tokens).encode()).hexdigest() == row["prompt_sha256"], row["id"]
            assert len(tokens) == row["usage"]["prompt_tokens"], row["id"]
    return baseline, inputs


def tap_parity():
    with np.load(RESULTS / "dflash_taps_w4a16.npz") as fixture, tempfile.TemporaryDirectory() as tmp:
        prompt = fixture["input_ids"].reshape(-1).tolist()
        assert len(prompt) == 22
        ar = run_cli(prompt, 24, "--dump-layer-inputs", tmp)
        captured = [np.fromfile(Path(tmp) / f"layer_{i}_input.f32", "<f4").reshape(22, 6656)
                    for i in (1, 13, 25, 37, 49)]
        expected = fixture["dflash_target_features"].reshape(22, -1)
        scores = {str(layer): min_cosine(expected[:, i*6656:(i+1)*6656], captured[i])
                  for i, layer in enumerate((1, 13, 25, 37, 49))}
        return prompt, ar, scores


def test_target_taps_and_greedy():
    prompt, ar, scores = tap_parity()
    assert min(scores.values()) >= .999, scores
    assert len(ar["generated_ids"]) == 24
    for name,k in (("native_dflash_k7",7), ("native_dflash_k15",15)):
        candidate = run_cli(prompt, 24, *MODES[name])
        assert candidate["generated_ids"] == ar["generated_ids"], name
        assert candidate["first_draft_ids"] == list(GOLDEN_FIRST_DRAFT[:k]), name


def transaction_cases(prompt, ar, inputs):
    checks = {}
    def test(name, tokens, budget, expected, proposal, accepted):
        candidate = run_cli(tokens, budget, "--test-proposals", csv(proposal))
        checks[name] = {"pass": candidate["generated_ids"] == expected and candidate["n_accepted"] == accepted
                        and candidate["spec_rounds"] == 1, "expected_accepted": accepted,
                        "actual_accepted": candidate["n_accepted"], "swap_delta_mib": candidate["swap_delta_mib"]}

    ids = ar["generated_ids"]
    for name, depth in (("reject_pos_0", 0), ("reject_mid", 3), ("full_accept", 7)):
        proposals = ids[1:8].copy()
        if depth < 7:
            proposals[depth] = (proposals[depth] + 1) % 202048
        test(name, prompt, 24, ids, proposals, depth)
    test("max_tokens_mid_block", prompt, 4, ids[:4], ids[1:16], 3)

    wrap = [200000, *(256+(i*997)%16384 for i in range(1,2046))]
    wrap_ar = run_cli(wrap, 20, "--ctx", 2080)["generated_ids"]
    # Stage rows 2046..2061, reject the first proposal: only position 2046 may be committed.
    test("wrap_reject_pos_0", wrap, 20, wrap_ar, [(wrap_ar[1]+1) % 202048, *wrap_ar[2:16]], 0)
    # Also commit a prefix that crosses slots 2047 -> 0 before discarding the suffix.
    test("wrap_reject_mid", wrap, 20, wrap_ar, [*wrap_ar[1:5], (wrap_ar[5]+1) % 202048, *wrap_ar[6:16]], 4)

    tool = inputs["json_tool_call"]
    tool_ar = run_cli(tool, 256)["generated_ids"]
    if tool_ar[-1] in EOS and len(tool_ar) > 3:
        # Replay all but the last three predictions as input; the EOS is an accepted proposal.
        prefix = tool + tool_ar[:-3]
        expected = run_cli(prefix, 16)["generated_ids"]
        if len(expected) in range(2, 8) and expected[-1] in EOS:
            test("eos_mid_block", prefix, 16, expected, expected[1:]+[123]*(8-len(expected)), len(expected)-1)
        else:
            checks["eos_mid_block"] = {"pass": False, "reason": "replay did not produce an early EOS"}
    else:
        checks["eos_mid_block"] = {"pass": False, "reason": "tool prompt did not produce EOS within 256 tokens"}
    return checks


def test_transactional_verification():
    prompt, ar, _ = tap_parity()
    checks = transaction_cases(prompt, ar, track_inputs()[1])
    assert all(c["pass"] for c in checks.values()), checks


def correctness(inputs):
    prompt, ar, scores = tap_parity()
    greedy = {name: run_cli(prompt, 24, *MODES[name]) for name in ("native_dflash_k7", "native_dflash_k15")}
    greedy["native_dflash_k7_fixed16"] = run_cli(prompt, 24, *MODES["native_dflash_k7"], "--dflash-fixed-block16")
    tx = transaction_cases(prompt, ar, inputs)
    return {"tap_min_cosine_by_layer_input": scores, "transactions": tx,
            "golden_greedy": {"native_ar": ar, **greedy},
            "checks": {"taps": min(scores.values()) >= .999, "transactions": all(c["pass"] for c in tx.values()),
                       "first_draft_oracle": all(r["first_draft_ids"] == list(GOLDEN_FIRST_DRAFT[:7 if name.endswith('_k7') else 15])
                                                  for name,r in greedy.items()),
                       "greedy_24_exact": len(ar["generated_ids"]) == 24 and all(
                           r["generated_ids"] == ar["generated_ids"] for r in greedy.values())}}


def summarize(rows):
    total = sum(r["decode_steps"] for r in rows.values())
    ms = sum(r["decode_ms"] for r in rows.values())
    rounds = sum(r["rounds"] for r in rows.values())
    spec_rounds = sum(r["spec_rounds"] for r in rows.values())
    return {"decode_tok_s": 1000*total/ms, "rounds": rounds, "committed_per_round": total/rounds,
            "tau_draft": sum(r["n_accepted"] for r in rows.values())/max(1,spec_rounds),
            "json_tool_call_tau": rows["json_tool_call"]["tau_draft"],
            "exact_native_ar_prompts": sum(r["matches_native_ar"] for r in rows.values()),
            **{key: sum(r[key]*r["rounds"] for r in rows.values())/rounds
               for key in ("avg_draft_ms", "avg_verify_ms", "avg_round_ms")},
            "json_tool_call_tok_s": rows["json_tool_call"]["decode_tok_s"],
            "max_swap_delta_mib": max(r["swap_delta_mib"] for r in rows.values())}


def benchmark(baseline, inputs, native_ar=None):
    results = {}
    for mode, flags in MODES.items():
        if mode == "native_ar" and native_ar is not None:
            assert set(native_ar) == set(inputs)-{"warmup"}
            assert all(row["prompt_tokens"] == len(inputs[p]) and len(row["generated_ids"]) <= baseline["max_tokens"]
                       for p,row in native_ar.items())
            results[mode] = native_ar
            continue
        results[mode] = {}
        for prompt, tokens in inputs.items():
            if prompt == "warmup":
                continue
            r = run_cli(tokens, baseline["max_tokens"], *flags, "--warmup-tokens", csv(inputs["warmup"]))
            reference = results["native_ar"][prompt]["generated_ids"] if mode != "native_ar" else r["generated_ids"]
            r["matches_native_ar"] = r["generated_ids"] == reference
            if not r["matches_native_ar"]:
                r["first_native_ar_mismatch"] = next((i for i,(a,b) in enumerate(zip(r["generated_ids"], reference)) if a!=b),
                                                       min(len(r["generated_ids"]),len(reference)))
            results[mode][prompt] = r
            print(f"{mode:24} {prompt:20} {r['decode_tok_s']:6.2f} tok/s; {r['avg_draft_ms']:.2f} draft / "
                  f"{r['avg_verify_ms']:.2f} verify ms; τ={r['tau_draft']:.2f}, match={r['matches_native_ar']}", flush=True)
    return results


def report(baseline, runs, correct, *, reused_native_ar=False):
    summary = {k:summarize(v) for k,v in runs.items()}
    t_a = {a["name"]: {"decode_tok_s": a["metrics_delta"]["decode_tok_s"],
        "tau_draft": a["metrics_delta"]["tau"], "per_prompt": {
        r["id"]: r["timings"]["predicted_per_second"] for r in a["rows"]}}
        for a in baseline["arms"] if a["name"] in ("ar","dflash_k7","dflash_k15")}
    spec = {k:s for k,s in summary.items() if k != "native_ar"}
    checks = {**correct["checks"], "mixed_23_tok_s": max(s["decode_tok_s"] for s in spec.values()) >= 23,
              "json_tool_call_40_tok_s": max(s["json_tool_call_tok_s"] for s in spec.values()) >= 40,
              "zero_incremental_swap": max(s["max_swap_delta_mib"] for s in summary.values()) <= 0}
    result = {"device": subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
              "os": platform.mac_ver()[0], "track_a_source": TRACK.name, "max_tokens": baseline["max_tokens"],
              "reused_native_ar": reused_native_ar,
              "pass": all(checks.values()), "checks": checks, "correctness": correct,
              "track_a": t_a, "summary": summary, "runs": runs}
    (RESULTS / "m2_gate.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    out = ["# Track C Milestone 2 hardware gate", "", f"{result['device']}, macOS {result['os']}: **{'PASS' if result['pass'] else 'FAIL'}**", "",
           "| Gate | Status |", "|---|---|"]
    out += [f"| {k} | {'PASS' if ok else 'FAIL'} |" for k,ok in checks.items()]
    out += ["", f"Minimum tap cosine: **{min(correct['tap_min_cosine_by_layer_input'].values()):.8f}**.", "",
            "| Arm | Native mixed tok/s | llama.cpp | Native tool tok/s | llama.cpp | Draft ms | Verify ms | Round ms | Tokens/round | Max swap Δ MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,s in summary.items():
        a=t_a.get(name.removeprefix("native_"))
        mix=f"{a['decode_tok_s']:.2f}" if a else "—"
        tool=f"{a['per_prompt']['json_tool_call']:.2f}" if a else "—"
        out.append(f"| {name} | {s['decode_tok_s']:.2f} | {mix} | {s['json_tool_call_tok_s']:.2f} | {tool} | "
                   f"{s['avg_draft_ms']:.2f} | {s['avg_verify_ms']:.2f} | {s['avg_round_ms']:.2f} | "
                   f"{s['committed_per_round']:.2f} | {s['max_swap_delta_mib']:.2f} |")
    out += ["", "| Arm | Mixed τ native / llama.cpp | Tool τ native | Exact native AR prompts |",
            "|---|---:|---:|---:|"]
    for name,s in summary.items():
        tau=t_a.get(name.removeprefix("native_"),{}).get("tau_draft")
        out.append(f"| {name} | {s['tau_draft']:.2f} / {f'{tau:.2f}' if tau is not None else '—'} | "
                   f"{s['json_tool_call_tau']:.2f} | {s['exact_native_ar_prompts']}/{len(runs[name])} |")
    out += ["", "| Prompt | AR native / llama.cpp | K7 native / llama.cpp | K15 native / llama.cpp | Adaptive native |",
            "|---|---:|---:|---:|---:|"]
    for p in runs["native_ar"]:
        cols=[f"{runs['native_'+m][p]['decode_tok_s']:.2f} / {t_a[m]['per_prompt'][p]:.2f}" for m in ("ar","dflash_k7","dflash_k15")]
        out.append(f"| {p} | {' | '.join(cols)} | {runs['native_dflash_adaptive'][p]['decode_tok_s']:.2f} |")
    out += ["", "Rates use summed decode tokens / summed wall time (prefill's first prediction excluded), with the same 256-token cap and EOS enabled. "
            "Prompt IDs are independently regenerated and checked against the Track A SHA-256 hashes. Track A uses GGUF Q4_K and hybrid target KV; "
            "native uses the packed INT4 checkpoints and FP16 target KV. Per-prompt token parity and per-width round timings are in the JSON."]
    if reused_native_ar:
        out.append("Native AR rows were reused from the first sweep on this host; the selector fix does not affect AR.")
    (RESULTS / "m2_gate.md").write_text("\n".join(out)+"\n")
    return result["pass"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--reuse-ar", type=Path, help="reuse an earlier M2 report's native AR baseline after an assistant-only change")
    args = parser.parse_args()
    baseline, inputs = track_inputs()
    ar = None
    if args.reuse_ar:
        previous = json.loads(args.reuse_ar.read_text())
        assert previous["track_a_source"] == TRACK.name and previous["max_tokens"] == baseline["max_tokens"]
        ar = previous["runs"]["native_ar"]
    runs = None if args.correctness_only else benchmark(baseline, inputs, ar)
    correct = correctness(inputs)
    print(json.dumps({k:v for k,v in correct.items() if k != "golden_greedy"}, indent=2), flush=True)
    passed = all(correct["checks"].values()) if runs is None else report(baseline, runs, correct, reused_native_ar=ar is not None)
    raise SystemExit(0 if passed else 1)
