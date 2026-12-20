#!/usr/bin/env python3
"""Text-only Muse Glimmer 1.5 oracle for Track B's MLX affine checkpoint.

The graph follows muse-glimmer.cpp; tensor values use the converted MLX weights
and MLX kernels, not GGUF arithmetic. W4A8 changes only projection activations
(per the QAT spec's `activations` section), not KV storage precision.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


DEFAULT_MODEL = Path.home() / "Models/muse-glimmer-1.5-mlx-q4gs128"
GOLDEN_LAYERS = (0, 1, 3, 13, 25, 37, 49, 51)


def fake_quant_int8(x):
    """RTNE symmetric INT8 Q/DQ along the last axis, with FP16-stored scales."""
    xf = x.astype(mx.float32)
    amax = mx.max(mx.abs(xf), axis=-1, keepdims=True)
    scale = mx.maximum(amax / 127.0, 2.0**-24).astype(mx.float16).astype(mx.float32)
    q = mx.clip(mx.round(xf / scale), -127, 127)
    return (q * scale).astype(x.dtype)


def apply_logit_transform(logits, multiplier, softcap):
    logits = logits.astype(mx.float32) * multiplier
    return softcap * mx.tanh(logits / softcap) if softcap else logits


@dataclass
class KVCache:
    """One contiguous position stream per batch; no padding or mixed lengths."""

    layers: list[tuple[mx.array, mx.array] | None]
    offset: int = 0  # Absolute position of the next token, even after SWA eviction.


def attention_mask(offset, length, past, window):
    if length == 1:
        return None  # The caller already clipped past to at most window - 1.
    if window is None or past + length <= window:
        return "causal"
    queries = mx.arange(offset, offset + length)[:, None]
    keys = mx.arange(offset - past, offset + length)[None, :]
    distance = queries - keys
    return (distance >= 0) & (distance < window)


class ShiftedRMSNorm(nn.RMSNorm):
    def __init__(self, width, eps):
        super().__init__(width, eps)
        self.weight = mx.zeros((width,))

    def __call__(self, x):
        # Track B leaves these raw; the GGUF converter folds in the +1 instead.
        weight = self.weight.astype(mx.float32) + 1.0
        return mx.fast.rms_norm(x, weight, self.eps).astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg, layer_index, linear):
        super().__init__()
        hidden = cfg["hidden_size"]
        self.head_dim = cfg["head_dim"]
        self.q_heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        q_width, kv_width = self.q_heads * self.head_dim, self.kv_heads * self.head_dim
        self.q_proj = linear(hidden, q_width)
        self.k_proj = linear(hidden, kv_width)
        self.v_proj = linear(hidden, kv_width)
        self.gate_proj = linear(hidden, q_width)
        self.o_proj = linear(q_width, hidden)
        self.eps = cfg["rms_norm_eps"]
        self.qk_scale_factor = cfg["qk_scale_factor"]
        kind = cfg["layer_types"][layer_index]
        theta = cfg["layer_rope_theta"][layer_index]
        if kind == "sliding_attention" and theta > 0 and cfg["sliding_window"] > 0:
            self.window = cfg["sliding_window"]
            # Track B preserves HF's half-split Q/K layout (unlike GGUF).
            self.rope = nn.RoPE(self.head_dim, traditional=False, base=theta)
        elif kind == "full_attention" and theta == 0:
            self.window = self.rope = None
        else:
            raise ValueError(f"Unsupported layer {layer_index}: {kind}, theta={theta}")

    def __call__(self, x, quantize, offset, previous):
        batch, length, _ = x.shape
        x = quantize(x)  # Shared input to Q, K, V and gate.

        def heads(y, n):
            return y.reshape(batch, length, n, self.head_dim).transpose(0, 2, 1, 3)

        q = heads(self.q_proj(x), self.q_heads)
        k = heads(self.k_proj(x), self.kv_heads)
        v = heads(self.v_proj(x), self.kv_heads)
        # GGUF synthesizes a constant Q norm weight and unit K norm weights.
        q = mx.fast.rms_norm(q, None, self.eps) * self.qk_scale_factor
        k = mx.fast.rms_norm(k, None, self.eps)
        if self.rope is not None:
            q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)

        past = 0
        if previous is not None:
            pk, pv = previous
            if self.window is not None:
                start = max(0, pk.shape[2] - (self.window - 1))
                pk, pv = pk[:, :, start:, :], pv[:, :, start:, :]
            past = pk.shape[2]
            if past:
                k, v = mx.concatenate((pk, k), axis=2), mx.concatenate((pv, v), axis=2)

        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5,
            mask=attention_mask(offset, length, past, self.window),
        )
        y = y.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        y = self.o_proj(quantize(mx.sigmoid(self.gate_proj(x)) * y))
        # Apply the window to each query above, then retain only the last window.
        # Clipping the new chunk before SDPA would break prefill.
        if self.window is not None and k.shape[2] > self.window:
            k = mx.contiguous(k[:, :, -self.window:, :])
            v = mx.contiguous(v[:, :, -self.window:, :])
        return y, (k, v)


class MLP(nn.Module):
    def __init__(self, cfg, linear):
        super().__init__()
        hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj = linear(hidden, inter)
        self.up_proj = linear(hidden, inter)
        self.down_proj = linear(inter, hidden)

    def __call__(self, x, quantize):
        x = quantize(x)
        return self.down_proj(quantize(nn.silu(self.gate_proj(x)) * self.up_proj(x)))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, index, linear):
        super().__init__()
        hidden, eps, post_eps = cfg["hidden_size"], cfg["rms_norm_eps"], cfg["post_norm_eps"]
        self.input_layernorm = ShiftedRMSNorm(hidden, eps)
        self.self_attn = Attention(cfg, index, linear)
        self.post_attention_layernorm = ShiftedRMSNorm(hidden, post_eps)
        self.pre_feedforward_layernorm = ShiftedRMSNorm(hidden, eps)
        self.mlp = MLP(cfg, linear)
        self.post_feedforward_layernorm = ShiftedRMSNorm(hidden, post_eps)

    def __call__(self, x, quantize, offset, previous):
        attn, kv = self.self_attn(self.input_layernorm(x), quantize, offset, previous)
        x = x + self.post_attention_layernorm(attn)
        ffn = self.mlp(self.pre_feedforward_layernorm(x), quantize)
        return x + self.post_feedforward_layernorm(ffn), kv


class MuseGlimmerTextModel(nn.Module):
    """Packed-weight model. Pass [batch, time] token IDs and an optional KVCache."""

    def __init__(self, config, act_quant="w4a16"):
        super().__init__()
        cfg, qcfg = config["text_config"], config["quantization"]
        group_size = qcfg["group_size"]
        if group_size not in (64, 128) or qcfg["bits"] != 4 or qcfg["mode"] != "affine":
            raise ValueError("Expected a Track B 4-bit affine checkpoint (gs=64 or 128)")
        if act_quant not in ("w4a16", "w4a8"):
            raise ValueError(f"Unsupported activation mode: {act_quant}")
        if (len(cfg["layer_types"]) != cfg["num_hidden_layers"]
                or len(cfg["layer_rope_theta"]) != cfg["num_hidden_layers"]):
            raise ValueError("Layer types and RoPE bases must cover all text layers")

        def linear(in_dim, out_dim):
            return nn.QuantizedLinear(in_dim, out_dim, bias=False, group_size=group_size,
                                      bits=4, mode="affine")

        # Keep the checkpoint namespace so MLX can load weights strictly by name.
        self.model = nn.Module()
        text = self.model.language_model = nn.Module()
        hidden, vocab = cfg["hidden_size"], cfg["vocab_size"]
        text.embed_tokens = nn.QuantizedEmbedding(vocab, hidden, group_size=group_size,
                                                  bits=4, mode="affine")
        text.layers = [DecoderLayer(cfg, i, linear) for i in range(cfg["num_hidden_layers"])]
        text.norm = nn.RMSNorm(hidden, cfg["rms_norm_eps"])
        self.lm_head = linear(hidden, vocab)
        self.rms_norm_eps = cfg["rms_norm_eps"]
        self.output_multiplier = cfg["output_multiplier"]
        self.softcap = cfg["final_logit_softcapping"]
        self.vocab_size = vocab
        self.eos_token_id = cfg.get("eos_token_id")
        self.act_quant = act_quant

    @classmethod
    def from_checkpoint(cls, directory, act_quant="w4a16"):
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        model = cls(config, act_quant)
        # Initialization is lazy: load_weights replaces the random tensors before
        # they are ever evaluated, including the embedding and vocabulary head.
        expected = dict(tree_flatten(model.parameters()))
        index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        if missing := expected.keys() - index.keys():
            raise ValueError(f"Checkpoint index is missing text tensors: {sorted(missing)}")
        by_shard = defaultdict(list)
        for name in expected:
            by_shard[index[name]].append(name)
        weights = []
        for shard, names in by_shard.items():
            tensors = mx.load(str(directory / shard))
            for name in names:
                if name not in tensors:
                    raise ValueError(f"Index lists {name}, but it is absent from {shard}")
                weights.append((name, tensors[name]))
        model.load_weights(weights, strict=True)
        model.eval()
        return model

    def new_cache(self):
        return KVCache([None] * len(self.model.language_model.layers))

    def __call__(self, tokens, cache=None, *, capture=None, capture_layers=(),
                 last_logits_only=False):
        """Return [B,T,V] FP32 logits (or [B,1,V]); capture post-residual states."""
        if tokens.ndim != 2 or not tokens.shape[0] or not tokens.shape[1]:
            raise ValueError("Expected nonempty [batch, time] token IDs")
        text = self.model.language_model
        quantize = fake_quant_int8 if self.act_quant == "w4a8" else _identity
        offset = cache.offset if cache is not None else 0
        # build_inp_embd has no Muse embedding scale; the graph adds weightless RMSNorm.
        x = mx.fast.rms_norm(text.embed_tokens(tokens), None, self.rms_norm_eps)
        for i, layer in enumerate(text.layers):
            previous = cache.layers[i] if cache is not None else None
            x, kv = layer(x, quantize, offset, previous)
            if cache is not None:
                cache.layers[i] = kv
            if capture is not None and i in capture_layers:
                capture[f"layer_{i}_hidden"] = x
        if cache is not None:
            cache.offset += tokens.shape[1]
        x = text.norm(x).astype(x.dtype)  # Final norm weight is NOT shifted.
        if capture is not None:
            capture["final_hidden"] = x
        if last_logits_only:
            x = x[:, -1:, :]
        return apply_logit_transform(self.lm_head(quantize(x)), self.output_multiplier, self.softcap)


def _identity(x):
    return x


def dump_golden(path, tokens, capture, logits):
    """Save [B,T] IDs, [B,T,H] states, [B,V] logits and sorted [B,K] top-k."""
    path = Path(path)
    final = logits[:, -1, :].astype(mx.float32)
    data = {name: x.astype(mx.float32) for name, x in capture.items()}
    data["input_ids"] = tokens.astype(mx.int32)
    data["final_logits"] = final
    # Stable descending sort gives lower IDs priority on ties.
    top = mx.argsort(-final, axis=-1)[:, :min(64, final.shape[-1])]
    data["top64_token_ids"] = top.astype(mx.int32)
    data["top64_logits"] = mx.take_along_axis(final, top, axis=-1)
    if path.suffix == ".npz":
        mx.savez(str(path), **data)
    elif path.suffix == ".safetensors":
        mx.save_safetensors(str(path), data)
    else:
        raise ValueError("Golden output must end with .npz or .safetensors")


def greedy_decode(model, logits, cache, max_new_tokens):
    """Generate for a single prompt, given its logits and populated cache."""
    generated = []
    for i in range(max_new_tokens):
        next_id = mx.argmax(logits[:, -1, :], axis=-1)
        token = next_id.item()
        generated.append(token)
        if token == model.eos_token_id or i + 1 == max_new_tokens:
            break
        logits = model(next_id[:, None], cache=cache, last_logits_only=True)
    return generated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Track B checkpoint directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", help="Comma-separated token IDs (used verbatim)")
    source.add_argument("--prompt", help="Raw text encoded with the checkpoint's tokenizer.json")
    parser.add_argument("--act-quant", choices=("w4a16", "w4a8"), default="w4a16")
    parser.add_argument("--max-tokens", type=int, default=0, help="Maximum new greedy tokens (default: 0)")
    parser.add_argument("--dump-golden", type=Path, help="Write prompt tensors to .npz or .safetensors")
    parser.add_argument("--golden-layers", choices=("selected", "all"), default="selected",
                        help=f"Hidden states to dump (default: {GOLDEN_LAYERS})")
    args = parser.parse_args(argv)
    if args.max_tokens < 0:
        parser.error("--max-tokens must be nonnegative")
    if args.dump_golden and args.dump_golden.suffix not in (".npz", ".safetensors"):
        parser.error("--dump-golden must end with .npz or .safetensors")

    tokenizer = None
    if args.tokens is not None:
        try:
            ids = [int(token) for token in args.tokens.split(",")]
        except ValueError:
            parser.error("--tokens must be a comma-separated list of integers")
    else:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        ids = tokenizer.encode(args.prompt).ids
    if not ids:
        parser.error("Input must contain at least one token")
    model = MuseGlimmerTextModel.from_checkpoint(args.model, args.act_quant)
    if any(token < 0 or token >= model.vocab_size for token in ids):
        parser.error(f"Token IDs must be in [0, {model.vocab_size})")
    tokens = mx.array([ids], dtype=mx.int32)
    cache = model.new_cache() if args.max_tokens else None
    capture = {} if args.dump_golden else None
    layers = range(len(model.model.language_model.layers)) if args.golden_layers == "all" else GOLDEN_LAYERS
    logits = model(tokens, cache=cache, capture=capture, capture_layers=layers,
                   last_logits_only=True)
    if args.dump_golden:
        dump_golden(args.dump_golden, tokens, capture, logits)
    if args.max_tokens:
        generated = greedy_decode(model, logits, cache, args.max_tokens)
        result = {"generated_ids": generated}
        if tokenizer is not None:
            result["text"] = tokenizer.decode(generated)
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(json.dumps({"next_token_id": mx.argmax(logits[0, -1]).item()}))


if __name__ == "__main__":
    main()
