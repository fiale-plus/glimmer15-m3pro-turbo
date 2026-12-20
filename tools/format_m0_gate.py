#!/usr/bin/env python3
"""Render M0 gate JSON as a compact comparison report."""
import argparse
import json
from pathlib import Path

SHAPES = (1, 8, 12, 16)
ASTRA_MS = (106.8, 138, 158, 168)
TRACK_A_MS = (121, 194, 269, 272)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _shaped(data, shape):
    for key in (str(shape), f"M={shape}", f"m{shape}"):
        if key in data:
            return data[key]
    return {}


def _find(data, shape, *keys):
    """Look up shape-indexed metrics across common report containers."""
    containers = [_mapping(data)]
    for name in ("weighted", "summary", "arms", "verdict"):
        item = _mapping(data.get(name))
        containers.append(item)
        containers.append(_mapping(_shaped(item, shape)))
    for container in containers:
        shaped = _mapping(_shaped(container, shape))
        for candidate in (shaped, container):
            for key in keys:
                if key in candidate and not isinstance(candidate[key], dict):
                    return candidate[key]
    return None


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def render(data):
    lines = ["# M0 gate summary", "", "| M | Measured round (ms) | Astra gate (ms) | Track A llama.cpp (ms) | Winning kernel geometry |", "|---:|---:|---:|---:|---|"]
    for shape, astra, track in zip(SHAPES, ASTRA_MS, TRACK_A_MS):
        measured = _find(data, shape, "round_ms", "measured_round_ms", "round_time_ms", "latency_ms", "ms")
        geometry = _find(data, shape, "winning_kernel_geometry", "kernel_geometry", "geometry", "winner")
        lines.append(f"| {shape} | {_fmt(measured)} | {astra:g} | {track:g} | {_fmt(geometry)} |")
    verdict = data.get("verdict")
    if verdict is not None and not isinstance(verdict, dict):
        lines += ["", f"**Verdict:** {_fmt(verdict)}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(json.loads(args.input.read_text())))


if __name__ == "__main__":
    main()
