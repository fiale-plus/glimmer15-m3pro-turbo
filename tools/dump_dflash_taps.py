#!/usr/bin/env python3
"""Capture selected post-layer residuals and save concatenated DFlash features."""
import argparse
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlx_glimmer_oracle import DEFAULT_MODEL, MuseGlimmerTextModel

CAPTURE_LAYERS = (0, 12, 24, 36, 48)


def build_dflash_features(taps):
    """Concatenate captured [B,T,H] layer states on their feature axis."""
    if len(taps) != len(CAPTURE_LAYERS):
        raise ValueError(f"Expected {len(CAPTURE_LAYERS)} layer taps")
    shape = taps[0].shape[:2]
    if any(t.ndim != 3 or t.shape[:2] != shape for t in taps):
        raise ValueError("All taps must have matching [B,T] dimensions")
    return mx.concatenate(taps, axis=-1).astype(mx.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", help="Comma-separated token IDs")
    source.add_argument("--prompt", help="Prompt encoded with checkpoint tokenizer")
    parser.add_argument("--act-quant", choices=("w4a16", "w4a8"), default="w4a16")
    parser.add_argument("--out", required=True, type=Path, help="Output .npz path")
    args = parser.parse_args(argv)
    if args.out.suffix != ".npz":
        parser.error("--out must end with .npz")
    if args.tokens is not None:
        try:
            ids = [int(x) for x in args.tokens.split(",")]
        except ValueError:
            parser.error("--tokens must be comma-separated integers")
    else:
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(str(args.model / "tokenizer.json")).encode(args.prompt).ids
    if not ids:
        parser.error("Input must contain at least one token")
    model = MuseGlimmerTextModel.from_checkpoint(args.model, args.act_quant)
    if any(token < 0 or token >= model.vocab_size for token in ids):
        parser.error(f"Token IDs must be in [0, {model.vocab_size})")
    capture = {}
    tokens = mx.array([ids], dtype=mx.int32)
    model(tokens, capture=capture, capture_layers=CAPTURE_LAYERS, last_logits_only=True)
    features = build_dflash_features([capture[f"layer_{i}_hidden"] for i in CAPTURE_LAYERS])
    mx.savez(str(args.out), input_ids=tokens.astype(mx.int32),
             dflash_target_features=features.astype(mx.float32))


if __name__ == "__main__":
    main()
