#!/usr/bin/env python3
"""Track A on a resident M3 Pro: fresh server per arm, cold prompts, exact greedy parity.

Uses native llama-server SSE because chat SSE can omit token IDs when its chat
parser buffers output. /apply-template still renders the model's chat/tool
prompt. The raw native text and IDs, not the derived ATEM fields, decide parity.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import socket
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERVER = Path.home() / "tmp/llama-cpp-glimmer15/build/bin/llama-server"
HOST = "127.0.0.1"
DEPTHS = (3, 5, 7, 11, 15)
PREFILL_LENGTHS = (1024, 4096, 16384)
SWAP_LIMIT_MIB = 0.01
SAMPLING = {"temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": False,
            "stream": True, "timings_per_token": False, "return_tokens": True}
# Native final events otherwise echo the entire prompt and generation settings.
FINAL_FIELDS = ["stop", "truncated", "tokens_evaluated", "tokens_predicted", "stop_type", "timings"]
COUNTERS = {
    "n_drafts": "spec_decode_num_drafts_total",
    "n_drafted": "spec_decode_num_draft_tokens_total",
    "n_accepted": "spec_decode_num_accepted_tokens_total",
    "prompt_tokens": "prompt_tokens_total",
    "prompt_cached_tokens": "prompt_tokens_cached_total",
    "prompt_seconds": "prompt_seconds_total",
    "predicted_tokens": "tokens_predicted_total",
    "predicted_seconds": "tokens_predicted_seconds_total",
}
POSITION_METRIC = "spec_decode_num_accepted_tokens_per_pos_total"
VM_FIELDS = ("pageins", "pageouts", "decompressions", "compressions")
TOOL = {"type": "function", "function": {"name": "currency.quote",
        "description": "Look up a currency conversion quote",
        "parameters": {"type": "object", "required": ["base", "quote", "amount"],
                       "properties": {"base": {"type": "string"}, "quote": {"type": "string"},
                                      "amount": {"type": "number"}}}}}
SYSTEM = "You are a helpful AI assistant. Use ASCII in your response. Reasoning strength: medium."


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_swap_mib(text):
    match = re.search(r"\bused\s*=\s*(\d+(?:\.\d+)?)\s*([BKMGTP])(?:i?B)?\b", text, re.I)
    if not match:
        raise ValueError(f"cannot read swap used from {text!r}")
    number, unit = match.groups()
    return float(number) * 1024 ** ("BKMGTP".index(unit.upper()) - 2)


def parse_vm_stat(text):
    counters = {key.lower(): int(value) for key, value in
                re.findall(r"^\s*(\w+):\s*(\d+)\.?\s*$", text, re.M)}
    missing = set(VM_FIELDS) - counters.keys()
    if missing:
        raise ValueError(f"vm_stat missing: {sorted(missing)}")
    return {key: counters[key] for key in (*VM_FIELDS, "swapins", "swapouts") if key in counters}


def command_output(*args, timeout=10, env=None):
    return subprocess.check_output(args, stderr=subprocess.STDOUT, text=True, timeout=timeout).strip()


def memory_snapshot(pid=None, *, include_footprint=False):
    snap = {"timestamp_utc": utc_now(), "pid": pid,
            "swap_used_mib": parse_swap_mib(command_output("sysctl", "vm.swapusage")),
            **parse_vm_stat(command_output("vm_stat")), "rss_mib": None, "footprint_mib": None}
    if pid is not None:
        snap["rss_mib"] = int(command_output("ps", "-o", "rss=", "-p", str(pid))) / 1024
    if pid is not None and include_footprint:
        try:
            text = command_output("footprint", "-p", str(pid), timeout=5)
            match = re.search(r"^\s*(?:Physical footprint(?:\s*\(current\))?|phys_footprint)\s*:\s*"
                              r"(\d+(?:\.\d+)?)\s*([BKMGTP])(?:i?B)?\b", text, re.M | re.I)
            if match:
                snap["footprint_mib"] = parse_swap_mib(f"used = {match[1]}{match[2]}")
            else:
                snap["footprint_note"] = "no current physical footprint found"
        except (OSError, subprocess.SubprocessError) as exc:
            snap["footprint_note"] = str(exc)
    return snap


def memory_delta(before, after):
    delta = {f"{key}_delta": after[key] - before[key] for key in
             (*VM_FIELDS, "swapins", "swapouts") if key in before and key in after}
    swap = round(after["swap_used_mib"] - before["swap_used_mib"], 6)
    return {**delta, "swap_delta_mib": swap, "swap_fail": swap > SWAP_LIMIT_MIB,
            **{f"{key.removesuffix('_mib')}_delta_mib": (
                round(after[key] - before[key], 6) if before[key] is not None and after[key] is not None else None
            ) for key in ("rss_mib", "footprint_mib")}}


_SAMPLE = re.compile(r"llamacpp:([\w]+)(?:\{([^}]*)\})?\s+(\S+)(?:\s+\d+)?\s*$")


def parse_prometheus_metrics(text):
    """Read just this fork's cumulative counters, ignoring gauges and unrelated series."""
    names = {name: key for key, name in COUNTERS.items()}
    result = {"n_accepted_per_pos": {}}
    for line in text.splitlines():
        match = _SAMPLE.fullmatch(line.strip())
        if not match:
            continue
        name, labels, value = match.groups()
        if name == POSITION_METRIC:
            pos = re.fullmatch(r'\s*position\s*=\s*"(\d+)"\s*', labels or "")
            if not pos:
                raise ValueError(f"invalid position labels: {line}")
            target, key = result["n_accepted_per_pos"], int(pos[1])
        elif name in names and labels is None:
            target, key = result, names[name]
        else:
            continue
        try:
            number = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"invalid counter: {line}") from exc
        timing = name.endswith("seconds_total")
        if (key in target or not number.is_finite() or number < 0
                or (not timing and number != number.to_integral_value())):
            raise ValueError(f"invalid or duplicate counter: {line}")
        if timing and not math.isfinite(float(number)):
            raise ValueError(f"counter out of range: {line}")
        target[key] = float(number) if timing else int(number)
    missing = set(COUNTERS) - result.keys()
    if missing:
        raise ValueError(f"/metrics missing counters: {sorted(missing)}")
    return result


def compute_spec_delta(before, after, k=None):
    """S_j = P(a verification round accepts position j), zero-based.

    Also report conditional continuation given acceptance at j-1 (no exposure
    counters exist to condition on whether position j was actually drafted).
    tau excludes the target/bonus token. S_K is zero past a K-token draft.
    """
    delta = {name: after[name] - before[name] for name in COUNTERS}
    left, right = before["n_accepted_per_pos"], after["n_accepted_per_pos"]
    counts = {j: right.get(j, 0) - left.get(j, 0) for j in sorted(left.keys() | right.keys())}
    if min((*delta.values(), *counts.values())) < 0:
        raise ValueError("counter reset or out-of-order /metrics snapshots")
    rounds, drafted, accepted = (delta[key] for key in ("n_drafts", "n_drafted", "n_accepted"))
    width = k if k is not None else max(counts, default=-1) + 1
    positions = [counts.get(j, 0) for j in range(width + 1)] if width else []
    if (accepted > drafted or sum(counts.values()) != accepted
            or any(counts[j] for j in counts if j >= width)
            or any(b > a for a, b in zip([rounds] + positions, positions))):
        raise ValueError("inconsistent speculative counters or draft depth")
    ratio = lambda n, d: n / d if d else None
    return {**delta, "n_accepted_per_pos": counts,
            "survival": {f"S_{j}": ratio(n, rounds) for j, n in enumerate(positions)},
            "conditional_survival": {f"S_{j}": ratio(n, prev) for j, (n, prev) in
                                     enumerate(zip(positions, [rounds] + positions))},
            "tau": ratio(accepted, rounds), "acceptance_rate": ratio(accepted, drafted),
            "acceptance_length_with_target": ratio(accepted + rounds, rounds),
            "prefill_tok_s": ratio(delta["prompt_tokens"], delta["prompt_seconds"]),
            "decode_tok_s": ratio(delta["predicted_tokens"], delta["predicted_seconds"])}


def check_greedy_parity(reference, candidate):
    def mismatch(a, b):
        return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

    a, b = reference.get("token_ids"), candidate.get("token_ids")
    complete = a is not None and b is not None and all(
        len(row["token_ids"]) == row.get("usage", {}).get("completion_tokens", len(row["token_ids"]))
        for row in (reference, candidate))
    text_a, text_b = reference["raw_text"], candidate["raw_text"]
    same_text = text_a == text_b
    same_input = reference.get("prompt_sha256") == candidate.get("prompt_sha256")
    same_stop = reference.get("finish_reason") == candidate.get("finish_reason")
    return {"match": bool(complete and a == b and same_text and same_input and same_stop),
            "token_ids_complete": complete, "same_prompt": same_input, "same_finish_reason": same_stop,
            "token_match": a == b if complete else None, "text_match": same_text,
            "first_token_mismatch": mismatch(a, b) if complete and a != b else None,
            "first_text_mismatch": mismatch(text_a, text_b) if not same_text else None}


@dataclass(frozen=True)
class Prompt:
    id: str
    text: str
    target_tokens: int = 0
    tool: bool = False


def build_prompt_suite():
    return [
        Prompt("python_intervals", "Implement merge_intervals(intervals) in Python with tests. Merge touching "
               "closed intervals, preserve the input, and explain complexity."),
        Prompt("python_toposort", "Write a Python function that returns a stable topological ordering of a DAG "
               "given a list of vertices and edges. Break ties by input order and detect cycles. Include examples."),
        Prompt("json_tool_call", "Call the supplied currency tool to quote 175 USD in JPY. Use the tool schema; "
               "do not invent a quote.", tool=True),
        Prompt("algorithm_reasoning", "Derive an O(n log n) algorithm to count inversions in an array with "
               "duplicates. Explain why ties do not count and trace it on [4, 2, 2, 1, 3]."),
        Prompt("code_review_1k", "Review these cache helpers. Identify the three largest correctness or "
               "maintainability risks and propose a small test for each.", 1024),
        Prompt("repo_context_4k", "Read the following repository excerpts. Propose a design to share expiration "
               "and validation across the handlers without changing their public signatures. Cite relevant code.", 4096),
    ]


def context_lines():
    policies = (
        '    if entry is None or now - entry.created > max_age:\n        return None',
        '    if entry is None or now - entry.created >= max_age:\n        return None',
        '    if entry is None or entry.created > now:\n        return None',
        '    if entry is None or not entry.value:\n        return None',
    )
    for i in range(512):
        yield (f"\n# cache/partition_{i:03}.py\n"
               f"def lookup_{i:03}(entries, key, now, max_age={30 + i % 17}):\n"
               "    entry = entries.get(key)\n"
               f"{policies[i % len(policies)]}\n"
               "    return entry.value\n")


def fit_prompt_tokens(encode, prompt):
    """Fit actual rendered model token IDs, not a word/character estimate.

    Trim at most the final extra context excerpt, preserving the closing chat
    wrapper. Native /completion accepts the resulting integer list as-is.
    """
    if not prompt.target_tokens:
        return encode(prompt.text)
    def render_context(context):
        return encode(f"{prompt.text}\n\n```python\n{context}\n```\n")

    lines = list(context_lines())
    short = render_context("")
    if len(short) >= prompt.target_tokens:
        raise ValueError("target does not leave room for context")
    lo, hi = 0, len(lines)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if len(render_context("".join(lines[:mid]))) < prompt.target_tokens:
            lo = mid
        else:
            hi = mid
    long = render_context("".join(lines[:hi]))
    excess = len(long) - prompt.target_tokens
    if excess < 0:
        raise ValueError("not enough generated context for target")
    if not excess:
        return long
    suffix_len = 0
    for a, b in zip(reversed(short), reversed(long)):
        if a != b:
            break
        suffix_len += 1
    cut = len(long) - suffix_len
    if not suffix_len or cut - excess < len(short) - suffix_len:
        raise ValueError("cannot preserve closing chat wrapper while fitting prompt")
    return long[:cut - excess] + long[cut:]


def fetch(port, path, timeout, payload=None):
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request("GET" if payload is None else "POST", path,
                     body=None if payload is None else json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}: {response.read(500)!r}")
        return response.read().decode("utf-8")
    finally:
        conn.close()


def prepare_prompt(args, prompt):
    def encode(text):
        chat = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]}
        if prompt.tool:
            chat["tools"] = [TOOL]
        rendered = json.loads(fetch(args.port, "/apply-template", args.timeout, chat))["prompt"]
        return json.loads(fetch(args.port, "/tokenize", args.timeout,
                                {"content": rendered, "add_special": True, "parse_special": True}))["tokens"]
    return fit_prompt_tokens(encode, prompt)


def atem_fields(text):
    """Best-effort ATEM display telemetry; never normalize the text used for parity."""
    content, reasoning, calls = [], [], []
    chunks = re.split(r"(?:<\|start\|>assistant)?(?: to=([\w.-]+))?<\|message\|>", text)
    for recipient, body in [(None, chunks[0]), *zip(chunks[1::2], chunks[2::2])]:
        body = re.split(r"<\|eo[mt]\|>", body, maxsplit=1)[0]
        if recipient == "self":
            reasoning.append(body)
        elif recipient in (None, "user"):
            content.append(body)
        else:
            for name, args in re.findall(r'<atem:invoke name="([\w.-]+)">(.*?)</atem:invoke>', body, re.S):
                values = {}
                for key, value in re.findall(r'<atem:parameter name="([\w.-]+)">(.*?)</atem:parameter>', args, re.S):
                    # ATEM strings are verbatim; structured/scalar parameters may be JSON.
                    try:
                        values[key] = value if key in ("base", "quote") else json.loads(value)
                    except ValueError:
                        values[key] = value
                calls.append({"type": "function", "function": {"name": name, "arguments": json.dumps(values)}})
    return {"content": "".join(content), "reasoning_content": "".join(reasoning), "tool_calls": calls}


def stream_completion(port, tokens, budget, timeout, require_full_budget=False):
    payload = {**SAMPLING, "prompt": tokens, "n_predict": budget, "ignore_eos": False,
               "response_fields": FINAL_FIELDS}
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    parts, ids, final = [], [], None
    ttft = None
    start = time.perf_counter()
    try:
        conn.request("POST", "/completion", body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"completion HTTP {response.status}: {response.read(500)!r}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"completion error: {event['error']}")
            text, token_ids = event.get("content") or "", event.get("tokens") or []
            if ttft is None and (text or token_ids):
                ttft = time.perf_counter() - start
            parts.append(text)
            ids.extend(token_ids)
            if event.get("stop") is True:
                final = event
    finally:
        conn.close()
    wall = time.perf_counter() - start
    if final is None or ttft is None or not final.get("timings"):
        raise RuntimeError("incomplete SSE stream: missing first token or final timings")
    if final.get("truncated"):
        raise RuntimeError("server truncated the request; increase --ctx")
    timings = final["timings"]
    prompt_n, generated = final["tokens_evaluated"], final["tokens_predicted"]
    if (timings["cache_n"] != 0 or timings["prompt_n"] != len(tokens) or prompt_n != len(tokens)
            or timings["predicted_n"] != generated or not 0 < generated <= budget
            or (require_full_budget and generated != budget)):
        raise RuntimeError(f"cold prompt or decode budget invariant failed: {timings}")
    raw_text = "".join(parts)
    return {"raw_text": raw_text, "token_ids": ids, "token_ids_complete": len(ids) == generated,
            **atem_fields(raw_text),
            "usage": {"prompt_tokens": prompt_n, "completion_tokens": generated,
                      "total_tokens": prompt_n + generated, "prompt_tokens_details": {"cached_tokens": 0}},
            "finish_reason": final["stop_type"], "timings": timings, "ttft_s": ttft, "wall_s": wall}


def read_metrics(args):
    return parse_prometheus_metrics(fetch(args.port, "/metrics", args.timeout))


def measure_prompt(args, prompt, tokens, budget, k, require_full_budget=False):
    if len(tokens) + budget + (k or 0) + 1 >= args.ctx:
        raise ValueError(f"{prompt.id} and its generation budget do not fit --ctx {args.ctx}")
    before = read_metrics(args)
    row = stream_completion(args.port, tokens, budget, args.timeout, require_full_budget)
    after = read_metrics(args)
    delta = compute_spec_delta(before, after, k)
    if (delta["prompt_cached_tokens"] or delta["prompt_tokens"] != len(tokens)
            or delta["predicted_tokens"] != row["usage"]["completion_tokens"]):
        raise RuntimeError(f"/metrics and final SSE disagree for {prompt.id}: {delta}")
    return {"id": prompt.id, "prompt_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            "target_prompt_tokens": prompt.target_tokens or None, "max_tokens": budget,
            "metrics_before": before, "metrics_after": after, "metrics_delta": delta, **row}


def server_env():
    # CLI settings and local model files must not be overridden by inherited
    # llama.cpp/GGML knobs (including Hugging Face model/repo settings).
    return {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}


def make_server_cli(args, k, hybrid):
    cli = [str(args.server), "-m", str(args.model), "--host", HOST, "--port", str(args.port),
           "--metrics", "-ngl", "999", "-fa", "on", "--no-warmup", "-c", str(args.ctx), "-np", "1",
           "--no-context-shift", "--cache-ram", "0", "--no-cache-idle-slots", "--special", "--jinja",
           "-ctk", "q4_1" if hybrid else "f16", "-ctv", "q4_1" if hybrid else "f16",
           "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16", "--spec-type",
           args.dflash_type if k else "none"]
    if k:
        cli += ["--spec-draft-model", str(args.draft_model), "--spec-draft-n-max", str(k), "-ngld", "999"]
    return cli


def wait_for_server(proc, args, log):
    deadline = time.monotonic() + args.startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}; see {log}")
        try:
            if json.loads(fetch(args.port, "/health", 1)).get("status") == "ok" and proc.poll() is None:
                return
        except (OSError, RuntimeError, http.client.HTTPException, ValueError):
            pass
        time.sleep(0.25)
    raise TimeoutError(f"server not healthy within {args.startup_timeout}s; see {log}")


def stop_server(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_arm(args, out, result, arm, prompts, budget):
    def snapshot(pid=None):
        return memory_snapshot(pid, include_footprint=args.footprint)

    k = arm["k"]
    log = Path(arm["server_log"])
    # Refuse to benchmark an existing listener or terminate someone else's server.
    with socket.socket() as test_socket:
        test_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        test_socket.bind((HOST, args.port))
    arm["timestamp_utc"] = utc_now()
    arm["memory_before_load"] = snapshot()
    with log.open("wb") as fh:
        proc = subprocess.Popen(arm["cli"], stdin=subprocess.DEVNULL, stdout=fh,
                                stderr=subprocess.STDOUT, env=server_env())
        arm["pid"] = proc.pid
        try:
            wait_for_server(proc, args, log)
            arm["memory_resident"] = snapshot(proc.pid)
            warm = Prompt("warmup", "Reply with OK.")
            arm["warmup"] = measure_prompt(args, warm, prepare_prompt(args, warm), 16, k)
            prepared = [(p, prepare_prompt(args, p)) for p in prompts]
            arm["metrics_before"] = read_metrics(args)
            arm["memory_before_measurement"] = snapshot(proc.pid)
            for prompt, tokens in prepared:
                before = snapshot(proc.pid) if args.mode == "prefill" else None
                row = measure_prompt(args, prompt, tokens, budget, k, require_full_budget=args.mode == "prefill")
                if before:
                    after = snapshot(proc.pid)
                    row.update(memory_before=before, memory_after=after, memory_delta=memory_delta(before, after))
                arm["rows"].append(row)
                write_result(out, result)
            arm["metrics_after"] = read_metrics(args)
            arm["metrics_delta"] = compute_spec_delta(arm["metrics_before"], arm["metrics_after"], k)
            for key in ("n_drafts", "n_drafted", "n_accepted", "prompt_tokens", "predicted_tokens", "prompt_cached_tokens"):
                if arm["metrics_delta"][key] != sum(row["metrics_delta"][key] for row in arm["rows"]):
                    raise RuntimeError(f"counter changed outside measured requests: {key}")
            spec = arm["metrics_delta"]
            if k and not spec["n_drafts"]:
                raise RuntimeError("DFlash arm recorded no verification rounds")
            if not k and any(spec[key] for key in ("n_drafts", "n_drafted", "n_accepted")):
                raise RuntimeError("AR arm unexpectedly recorded speculative decoding")
        finally:
            try:
                arm["memory_after"] = snapshot(proc.pid if proc.poll() is None else None)
                arm["memory_delta"] = memory_delta(arm["memory_before_load"], arm["memory_after"])
                if "memory_before_measurement" in arm:
                    arm["measurement_memory_delta"] = memory_delta(arm["memory_before_measurement"], arm["memory_after"])
                    arm["memory_delta"]["swap_fail"] |= arm["measurement_memory_delta"]["swap_fail"]
            finally:
                stop_server(proc)
    snapshots = [arm[key] for key in ("memory_before_load", "memory_resident", "memory_before_measurement")]
    snapshots += [row[key] for row in arm["rows"] for key in ("memory_before", "memory_after") if key in row]
    snapshots.append(arm["memory_after"])
    swap_baseline = snapshots[0]["swap_used_mib"]
    for snap in snapshots[1:]:
        used = snap["swap_used_mib"]
        arm["memory_delta"]["swap_fail"] |= round(used - swap_baseline, 6) > SWAP_LIMIT_MIB
        swap_baseline = min(swap_baseline, used)
    arm["zero_swap"] = (all(s["swap_used_mib"] == 0 for s in snapshots)
                        and not arm["memory_delta"].get("swapouts_delta", 0))


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def markdown(result):
    arms = result["arms"]
    heading = [f"# Track A {result['mode']}", "", f"UTC: {result['timestamp_utc']}",
               f"Measurement status: **{result['status']}**", ""]
    if result["mode"] == "prefill":
        heading += ["| KV | Input tokens | TTFT (s) | Prefill tok/s | RSS MiB | Swap Δ MiB | Pageins Δ | 8-token parity |",
                    "|---|---:|---:|---:|---:|---:|---:|---|"]
        for arm in arms:
            for row in arm["rows"]:
                mem, parity = row["memory_delta"], row.get("parity")
                heading.append(f"| {arm['name']} | {row['usage']['prompt_tokens']} | {fmt(row['ttft_s'], 3)} | "
                               f"{fmt(row['metrics_delta']['prefill_tok_s'])} | {fmt(row['memory_after']['rss_mib'])} | "
                               f"{fmt(mem['swap_delta_mib'])} | {mem['pageins_delta']} | "
                               f"{'reference' if parity is None else ('PASS' if parity['match'] else 'FAIL')} |")
        return "\n".join(heading) + "\n"
    ar_speed = arms[0].get("metrics_delta", {}).get("decode_tok_s") if arms else None
    heading += ["| Arm | AR tok/s | DFlash tok/s | τ | Survival S₀…S_K | Greedy parity | RSS MiB | Swap Δ MiB | Pageins Δ | Astra gate |",
                "|---|---:|---:|---:|---|---|---:|---:|---:|---|"]
    for arm in arms:
        d, m, k = arm.get("metrics_delta", {}), arm.get("memory_delta", {}), arm["k"]
        survival = ", ".join(f"{s}={fmt(p, 3)}" for s, p in d.get("survival", {}).items()) or "—"
        parity = arm.get("parity")
        parity_count = "—" if parity is None else f"{parity['matched']}/{parity['total']}"
        heading.append(f"| {arm['name']} | {fmt(ar_speed)} | {fmt(d.get('decode_tok_s') if k else None)} | "
                       f"{fmt(d.get('tau'))} | {survival} | {parity_count} | "
                       f"{fmt(arm.get('memory_after', {}).get('rss_mib'))} | {fmt(m.get('swap_delta_mib'))} | "
                       f"{m.get('pageins_delta', '—')} | {arm.get('astra_gate', {}).get('status', '—')} |")
    heading += ["", f"Speculative implementation: `{result['dflash_type']}`. "
                "Rates use summed server counter deltas, excluding warmup. S₀ is first-position survival; "
                "S_K is the terminal zero past depth K. τ counts accepted draft tokens per round, excluding "
                "the target token. Arm memory deltas include model load.", "",
                "Astra gate: τ ≥ 4.5, decode ≥ 23 tok/s, and zero observed swap."]
    return "\n".join(heading) + "\n"


def write_result(path, result):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def gguf_info(path):
    if not path.is_file():
        raise ValueError(f"expected local GGUF file: {path}")
    with path.open("rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
    # Record every GGUF shard that the model loader will open.
    shard = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", path.name)
    files = [path] if not shard else [path.with_name(f"{shard[1]}-{i:05}-of-{shard[2]}.gguf")
                                      for i in range(1, int(shard[2]) + 1)]
    return [{"path": str(p), "bytes": p.stat().st_size} for p in files]


def repo_commit(path):
    try:
        return command_output("git", "-C", str(path.parent), "rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return None


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("sweep", "prefill", "smoke"), default="smoke")
    cli.add_argument("--server", type=Path, default=DEFAULT_SERVER, help="local llama-server executable")
    cli.add_argument("--model", type=Path, required=True, help="local target GGUF")
    cli.add_argument("--draft-model", type=Path, help="local draft GGUF (required for sweep/smoke)")
    cli.add_argument("--dflash-type", choices=("draft-dflash", "draft-dflash2"), default="draft-dflash",
                     help="speculative implementation (default: draft-dflash; opt in to draft-dflash2)")
    cli.add_argument("--port", type=int, default=18081)
    cli.add_argument("--ctx", type=int, help="context size (default: 8192; prefill: 18432)")
    cli.add_argument("--max-tokens", type=int, help="decode budget (default: sweep 256, smoke 32; prefill fixed at 8)")
    cli.add_argument("--hybrid-kv", action="store_true", help="use hybrid KV for all sweep/smoke arms")
    cli.add_argument("--footprint", action="store_true", help="also sample footprint; may perturb the system")
    cli.add_argument("--timeout", type=float, default=240, help="HTTP socket timeout in seconds")
    cli.add_argument("--startup-timeout", type=float, default=240, help="server health deadline in seconds")
    cli.add_argument("--results-dir", type=Path, default=ROOT / "results")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    prefill = args.mode == "prefill"
    args.ctx = args.ctx if args.ctx is not None else (18432 if prefill else 8192)
    budget = args.max_tokens if args.max_tokens is not None else {"prefill": 8, "smoke": 32, "sweep": 256}[args.mode]
    if (not 0 < args.port < 65536 or budget < 1 or args.ctx < 1
            or any(not math.isfinite(t) or t <= 0 for t in (args.timeout, args.startup_timeout))):
        cli.error("invalid port, budget, context size, or timeout")
    if prefill and (budget != 8 or args.hybrid_kv or args.ctx <= max(PREFILL_LENGTHS) + 9):
        cli.error("prefill compares both KV modes, requires exactly 8 output tokens and --ctx > 16393")
    if not prefill and not args.draft_model:
        cli.error("--draft-model is required for sweep/smoke; only local GGUFs are used")
    try:
        args.server = args.server.expanduser().resolve(strict=True)
        args.model = args.model.expanduser().resolve()
        args.draft_model = args.draft_model.expanduser().resolve() if args.draft_model else None
        models = {"target": gguf_info(args.model), "draft": gguf_info(args.draft_model) if not prefill else None}
        version = command_output(str(args.server), "--version", env=server_env())
        host = {field: command_output("sysctl", "-n", key) for field, key in
                [("chip", "machdep.cpu.brand_string"), ("model", "hw.model"), ("ram_bytes", "hw.memsize")]}
        host["ram_bytes"] = int(host["ram_bytes"])
        if host["chip"] != "Apple M3 Pro":
            raise ValueError(f"Track A requires Apple M3 Pro, found {host['chip']}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))
    if prefill:
        prompts = [Prompt(f"prefill_{n}", "Read this cache repository and summarize its shared lookup policy.", n)
                   for n in PREFILL_LENGTHS]
        plan = [("kv_fp16", None, False), ("kv_hybrid_q4_swa_f16", None, True)]
    else:
        prompts = build_prompt_suite()[:1] if args.mode == "smoke" else build_prompt_suite()
        plan = [("ar", None, args.hybrid_kv)] + [(f"dflash_k{k}", k, args.hybrid_kv)
                                                  for k in ((7,) if args.mode == "smoke" else DEPTHS)]
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%S_%fZ")
    args.results_dir = args.results_dir.expanduser().resolve()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / f"track_a_{args.mode}_{stamp}.json"
    result = {"mode": args.mode, "timestamp_utc": now.isoformat(), "host": host,
              "llama_server_version": version, "llama_server_git_commit": repo_commit(args.server),
              "harness_git_commit": repo_commit(Path(__file__).resolve()), "gguf_files": models,
              "request_settings": {**SAMPLING, "ignore_eos": False, "response_fields": FINAL_FIELDS},
              "max_tokens": budget,
              "warmup_calls_per_arm": 1, "footprint_enabled": args.footprint,
              "dflash_type": None if prefill else args.dflash_type, "status": "running", "arms": []}
    write_result(out, result)
    try:
        for name, k, hybrid in plan:
            arm = {"name": name, "k": k, "hybrid_kv": hybrid, "rows": [],
                   "cli": make_server_cli(args, k, hybrid),
                   "server_log": str(out.with_suffix(f".{name}.log"))}
            result["arms"].append(arm)
            print(f"Measuring {name} …", flush=True)
            run_arm(args, out, result, arm, prompts, budget)
            if len(result["arms"]) > 1:
                ref = {r["id"]: r for r in result["arms"][0]["rows"]}
                for row in arm["rows"]:
                    row["parity"] = check_greedy_parity(ref[row["id"]], row)
                arm["parity"] = {"matched": sum(r["parity"]["match"] for r in arm["rows"]), "total": len(prompts)}
            if k:
                spec = arm["metrics_delta"]
                checks = {"tau_ge_4_5": spec["tau"] >= 4.5,
                          "decode_ge_23": (spec["decode_tok_s"] or 0) >= 23,
                          "zero_swap": arm["zero_swap"]}
                arm["astra_gate"] = {**checks, "status": "PASS" if all(checks.values()) else "FAIL"}
            write_result(out, result)
        result["status"] = "failed" if any(
            a["memory_delta"]["swap_fail"] or any(not r.get("parity", {}).get("match", True) for r in a["rows"])
            or any(not r["token_ids_complete"] for r in a["rows"])
            for a in result["arms"]) else "passed"
    except (OSError, RuntimeError, ValueError, http.client.HTTPException, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(result["error"], flush=True)
    finally:
        write_result(out, result)
        out.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(f"{result['status']}: {out} and {out.with_suffix('.md')}")
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
