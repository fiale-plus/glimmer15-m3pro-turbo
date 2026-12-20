"""Track C M1 hardware gate. Run from any directory with numpy and Metal 4.

    python tests/test_m1_golden.py [--correctness-only]
    pytest -q tests/test_m1_golden.py

Full runs write results/m1_gate.{json,md}, including failed measurements.
"""

import argparse
import json
import os
import platform
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LAYERS = (0, 1, 3, 13, 25, 37, 49, 51)
LIMITS = {"worst_hidden_cosine": 0.999, "logit_cosine": 0.9995,
          "wrap_logit_cosine": 0.9995, "ar_tok_s": 8.84, "prefill_4k_tok_s": 85.0}


def run_cli(*args):
    binary = os.environ.get("GLIMMER_M1_CLI", str(ROOT / "build/glimmer15_cli"))
    model = os.environ.get("GLIMMER_M1_MODEL")
    cmd = [binary, *(["--model", model] if model else []), *map(str, args)]
    p = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=600, cwd=ROOT)
    return json.loads(p.stdout)


def csv(tokens):
    return ",".join(map(str, tokens))


def min_cosine(a, b):
    a = a.reshape(-1, a.shape[-1]).astype(np.float64)
    b = b.reshape(a.shape).astype(np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise AssertionError("non-finite golden comparison")
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    assert np.all(denominator > 0), "zero-norm golden comparison"
    return float(np.clip(np.min(np.sum(a*b, axis=1) / denominator), -1, 1))


def measure(correctness_only=False):
    reference = json.loads((RESULTS / "track_b_w4a16_vs_w4a8.json").read_text())
    prompt, expected = reference["prompt_ids"], reference["w4a16"]["generated_ids"]
    assert len(prompt) == 22 and len(expected) == 24
    with tempfile.TemporaryDirectory(prefix="glimmer-m1-") as temp:
        temp = Path(temp)
        gold = temp / "gold"
        native = run_cli("--tokens", csv(prompt), "--max-tokens", 24, "--dump-golden", gold)
        with np.load(RESULTS / "golden_w4a16.npz") as fixture:
            np.testing.assert_array_equal(fixture["input_ids"].reshape(-1), prompt)
            hidden = {key: min_cosine(fixture[key], np.fromfile(gold / (key+".f32"), "<f4"))
                      for key in [*(f"layer_{i}_hidden" for i in LAYERS), "final_hidden"]}
            logits = np.fromfile(gold / "final_logits.f32", "<f4")
            logit_cosine = min_cosine(fixture["final_logits"], logits)
            top1 = int(fixture["top64_token_ids"].reshape(-1)[0])
            assert top1 == int(np.argmax(fixture["final_logits"])) == expected[0]
        # Distinguish the old ring entries from the incoming keys overwritten at 2048.
        long_prompt = csv([200000, *(256+(i*997)%16384 for i in range(1,2052))])
        whole = run_cli("--tokens", long_prompt, "--dump-logits", temp / "whole", "--ctx", 2052)
        split = run_cli("--tokens", long_prompt, "--prefill-split", 2047,
                        "--dump-logits", temp / "split", "--ctx", 2052)
        whole_logits = np.fromfile(temp / "whole/final_logits.f32", "<f4")
        split_logits = np.fromfile(temp / "split/final_logits.f32", "<f4")
        wrap_cosine = min_cosine(whole_logits, split_logits)
        wrap_top1 = (whole["next_token_id"] == split["next_token_id"]
                     == int(np.argmax(whole_logits)) == int(np.argmax(split_logits)))
    greedy_match = sum(a == b for a, b in zip(native["generated_ids"], expected))
    measured = {"worst_hidden_cosine": min(hidden.values()), "logit_cosine": logit_cosine,
                "wrap_logit_cosine": wrap_cosine}
    checks = {"top1": native["next_token_id"] == int(np.argmax(logits)) == top1,
              "greedy_24_exact": native["generated_ids"] == expected, "wrap_top1": wrap_top1}
    runs = {"golden": native, "wrap_whole": whole, "wrap_split_2047_5": split}
    if not correctness_only:
        runs.update(ar_128=run_cli("--tokens", csv(prompt), "--max-tokens", 129, "--ignore-eos"),
                    prefill_1k=run_cli("--bench-prefill", 1024),
                    prefill_4k=run_cli("--bench-prefill", 4096))
        measured.update(ar_tok_s=runs["ar_128"]["decode_tok_s"], prefill_4k_tok_s=runs["prefill_4k"]["prefill_tok_s"])
        checks["decode_steps"] = runs["ar_128"]["decode_steps"] >= 128
    checks.update({name: value >= LIMITS[name] for name, value in measured.items()})
    checks["zero_incremental_swap"] = all(r["swap_delta_mib"] <= 0 for r in runs.values())
    return {"device": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "os": platform.mac_ver()[0], "correctness_only": correctness_only, "pass": all(checks.values()),
            "checks": checks, "limits": LIMITS, "measured": measured, "hidden_min_cosine_by_tensor": hidden,
            "greedy_id_matches": greedy_match, "runs": runs}


def report(result):
    (RESULTS / "m1_gate.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    verdict = "PASS" if result["pass"] else "FAIL"
    out = ["# Track C Milestone 1 hardware gate", "", f"{result['device']}, macOS {result['os']}: **{verdict}**", "",
           "| Gate | Measured | Required | Status |", "|---|---:|---:|---|"]
    for key, value in result["measured"].items():
        status = "PASS" if result["checks"][key] else "FAIL"
        out.append(f"| {key} | {value:.8g} | ≥ {LIMITS[key]} | {status} |")
    for key in ("top1", "greedy_24_exact", "wrap_top1", "zero_incremental_swap"):
        status = "PASS" if result["checks"][key] else "FAIL"
        value = f"{result['greedy_id_matches']}/24" if key == "greedy_24_exact" else status
        out.append(f"| {key} | {value} | PASS | {status} |")
    out += ["", "| Run | Prefill tok/s | Decode tok/s | TTFT (s) | RSS (MiB) | Swap Δ (MiB) |",
            "|---|---:|---:|---:|---:|---:|"]
    for key, run in result["runs"].items():
        cols = " | ".join(f"{run[k]:.2f}" for k in ("prefill_tok_s", "decode_tok_s", "ttft_s", "rss_mib", "swap_delta_mib"))
        out.append(f"| {key} | {cols} |")
    out += ["", "Wall-clock rates exclude model/PSO initialization but include lazy mmap page-in and Metal submission/wait.",
            "TTFT is measured from the start of prefill. RSS is process RSS; Metal-managed residency is not included in that metric.",
            "Hidden cosine is the minimum over every token and captured layer, including the final norm."]
    (RESULTS / "m1_gate.md").write_text("\n".join(out) + "\n")
    return verdict


def test_m1_golden():
    result = measure()
    report(result)
    assert result["pass"], result["checks"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correctness-only", action="store_true", help="skip speed benchmarks and do not overwrite gate files")
    result = measure(parser.parse_args().correctness_only)
    if result["correctness_only"]:
        print(json.dumps({key: result[key] for key in ("checks", "measured", "greedy_id_matches")}, indent=2))
    else:
        print(f"M1: {report(result)} — {RESULTS / 'm1_gate.md'}")
    raise SystemExit(0 if result["pass"] else 1)
