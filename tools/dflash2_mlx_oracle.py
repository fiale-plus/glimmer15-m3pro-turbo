#!/usr/bin/env python3
"""Independent first-block DFlash-2 cross-check (MLX + NumPy, not a benchmark).

Uses the M2 tap fixture or `glimmer15_cli --dump-layer-inputs` for the same
22-token prompt. Compare the output with `first_draft_ids` in the native CLI.
"""

import argparse
import json
from pathlib import Path
import struct

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def tensor_from_shard(directory, index, key):
    p = directory / index[key]
    with p.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(size))[key]
    return np.memmap(p, mode="r", dtype={"U8": "u1", "F16": "<f2"}[meta["dtype"]],
                     offset=8+size+meta["data_offsets"][0], shape=tuple(meta["shape"]))


def draft(taps, anchor, count, draft_dir, target_dir):
    assistant = mx.load(str(draft_dir / "model.safetensors"))
    index = json.loads((target_dir / "model.safetensors.index.json").read_text())["weight_map"]

    def linear(x, key, src=assistant):
        p, s, z = (src[key + suffix] for suffix in (".weight_packed", ".weight_scale", ".weight_offset"))
        # MLX affine Q4 supports gs=128. Split each gs=256 metadata group in two.
        scales = mx.repeat(s, 2, axis=-1)
        bias = mx.repeat((s.astype(mx.float32)*z.astype(mx.float32)).astype(mx.float16), 2, axis=-1)
        return mx.quantized_matmul(x.astype(mx.float16), p.view(mx.uint32), scales, bias,
                                   group_size=128, bits=4).astype(mx.float32)

    def norm(x, key):
        return mx.fast.rms_norm(x.astype(mx.float32), assistant[key+".weight"].astype(mx.float32), 1e-5)

    def conv(x, coeff, base, side):
        weights = mx.repeat(coeff.reshape(-1, 2, 2, 416)[:, side], 16, axis=-1) + base[side].astype(mx.float32)
        previous = mx.concatenate((mx.zeros_like(x[:1]), x[:-1]), axis=0)
        return weights[:, 0]*x + weights[:, 1]*previous

    def rope(x, pos):
        return mx.fast.rope(x, 128, traditional=False, base=500000, scale=1, offset=pos)

    def kv(x, pre, pos):
        k = norm(linear(x, pre+"k_proj").reshape(-1, 8, 128), pre+"k_norm").transpose(1, 0, 2)[None]
        v = linear(x, pre+"v_proj").reshape(-1, 8, 128).transpose(1, 0, 2)[None]
        return tuple(t.astype(mx.bfloat16).astype(mx.float16) for t in (rope(k, pos), v))

    ids = [anchor] + [201818]*(count-1)
    embedding = "model.language_model.embed_tokens"
    p, s, z = (tensor_from_shard(target_dir, index, embedding+suffix)[ids]
               for suffix in (".weight_packed", ".weight_scale", ".weight_offset"))
    codes = np.stack((p & 15, p >> 4), axis=-1).reshape(count, -1, 256).astype("f4")
    x = mx.array(((codes+z[..., None])*s[..., None]).reshape(count, -1))
    context = norm(linear(taps, "fc"), "hidden_norm")
    pos = taps.shape[0]
    left = (mx.arange(pos+count)[None, :] > mx.arange(pos, pos+count)[:, None]-2048)
    for i in range(5):
        layer = f"layers.{i}."
        att, mlp = layer+"self_attn.", layer+"mlp."
        for stage, name in enumerate(("attention_conv.", "mlp_conv.")):
            y = norm(x, layer+("input_layernorm" if stage == 0 else "post_attention_layernorm")).astype(mx.float16)
            coeff = (y @ assistant[layer+name+"kernel_projection.weight"].astype(mx.float16).T).astype(mx.float32)
            base = assistant[layer+name+"base_kernel"]
            y = conv(y, coeff, base, 0)
            if stage == 0:
                q = norm(linear(y, att+"q_proj").reshape(-1, 32, 128), att+"q_norm").transpose(1, 0, 2)[None]
                q = rope(q, pos).astype(mx.float16)
                ck, cv = kv(context, att, 0)
                nk, nv = kv(y, att, pos)
                value = mx.fast.scaled_dot_product_attention(q, mx.concatenate((ck, nk), axis=2),
                            mx.concatenate((cv, nv), axis=2), scale=128**-.5, mask=left)
                y = linear(value[0].transpose(1, 0, 2).reshape(count, -1), att+"o_proj")
            else:
                gate, up = linear(y, mlp+"gate_proj"), linear(y, mlp+"up_proj")
                y = linear(gate*mx.sigmoid(gate)*up, mlp+"down_proj")
            x = x + conv(y, coeff, base, 1)
        mx.eval(x)
    y = norm(x, "norm")
    head = {f"lm_head.{s}": mx.array(tensor_from_shard(target_dir, index, f"lm_head.{s}"))
            for s in ("weight_packed", "weight_scale", "weight_offset")}
    logits = np.array(linear(y, "lm_head", head))
    sel = "candidate_selector."
    gate = np.array((y.astype(mx.float16) @ assistant[sel+"hidden_projection.weight"].astype(mx.float16).T)
                    .astype(mx.float32))
    selected, prev = [], anchor
    vocab_ids = np.arange(logits.shape[1])
    for row in range(1, count):
        candidate = np.lexsort((vocab_ids, -logits[row]))[:16]
        a = np.array(assistant[sel+"predecessor_codebook"][prev].astype(mx.float32))
        b = np.array(assistant[sel+"successor_codebook"][mx.array(candidate)].astype(mx.float32))
        prev = int(candidate[np.argmax(logits[row, candidate]+(b*(a*gate[row])).sum(axis=-1))])
        selected.append(prev)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assistant", type=Path, default=Path.home()/"Models/muse-glimmer-1.5-int4-assistant")
    parser.add_argument("--model", type=Path, default=Path.home()/"Models/muse-glimmer-1.5-int4")
    parser.add_argument("--native-taps", type=Path, help="directory of layer_1_input.f32 etc. from CLI")
    parser.add_argument("--anchor", type=int, default=328)
    parser.add_argument("--draft-k", type=int, choices=(7, 15), default=7)
    args = parser.parse_args()
    if args.native_taps:
        taps = np.concatenate([np.fromfile(args.native_taps/f"layer_{i}_input.f32", "<f4").reshape(-1, 6656)
                               for i in (1, 13, 25, 37, 49)], axis=-1)
    else:
        with np.load(ROOT/"results/dflash_taps_w4a16.npz") as fixture:
            taps = fixture["dflash_target_features"][0]
    print(json.dumps(draft(mx.array(taps), args.anchor, args.draft_k+1, args.assistant, args.model)))
