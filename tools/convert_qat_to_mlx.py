#!/usr/bin/env python3
"""Lossless conversion of Muse fractional-Q4 checkpoints to MLX affine layout."""
import argparse
import gc
import json
import os
import shutil
from pathlib import Path

import mlx.core as mx


def is_vision_tensor(name: str) -> bool:
    return name.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.", "vision_tower.", "vision_adapter.", "vision_projection."))


def repack_u8_nibbles_to_mlx_u32(weight_packed: mx.array) -> mx.array:
    n, half_k = weight_packed.shape
    if half_k % 4:
        raise ValueError("packed row width must be divisible by 4")
    return mx.contiguous(weight_packed).view(mx.uint32)


def replicate_gs256_to_mlx(weight_scale: mx.array, weight_offset: mx.array, group_size: int = 128):
    if group_size not in (64, 128):
        raise ValueError(f"Unsupported MLX group_size={group_size}; expected 64 or 128")
    factor = 256 // group_size
    scales_f16 = weight_scale.astype(mx.float16)
    biases_f16 = (weight_offset.astype(mx.float32) * weight_scale.astype(mx.float32)).astype(mx.float16)
    # mx.repeat returns a non-contiguous view that silently corrupts mx.dequantize in MLX 0.32.1!
    return (
        mx.contiguous(mx.repeat(scales_f16, factor, axis=-1)),
        mx.contiguous(mx.repeat(biases_f16, factor, axis=-1)),
    )


def replicate_gs256_to_mlx_gs64(weight_scale: mx.array, weight_offset: mx.array):
    return replicate_gs256_to_mlx(weight_scale, weight_offset, group_size=64)


def _codes(weight_packed):
    b = weight_packed.astype(mx.uint32)
    return mx.stack((b & 15, b >> 4), axis=-1).reshape(weight_packed.shape[0], -1)


def meta_exact_dequant_f32(weight_packed, weight_scale, weight_offset):
    n, width = weight_packed.shape
    codes = _codes(weight_packed).astype(mx.float32)
    k = width * 2
    return ((codes.reshape(n, k // 256, 256) + weight_offset.astype(mx.float32)[..., None]) * weight_scale.astype(mx.float32)[..., None]).reshape(n, k)


def meta_exact_dequant(weight_packed, weight_scale, weight_offset):
    return meta_exact_dequant_f32(weight_packed, weight_scale, weight_offset).astype(mx.bfloat16)


def check_module_parity(weight_packed, weight_scale, weight_offset, group_size: int = 128):
    target_f32 = meta_exact_dequant_f32(weight_packed, weight_scale, weight_offset)
    target_bf = target_f32.astype(mx.bfloat16)
    w = repack_u8_nibbles_to_mlx_u32(weight_packed)
    scales, biases = replicate_gs256_to_mlx(weight_scale, weight_offset, group_size=group_size)
    got_f16 = mx.dequantize(w, scales, biases, group_size=group_size, bits=4, mode="affine")
    got_f32 = got_f16.astype(mx.float32)
    delta = got_f32 - target_f32
    got_bf = got_f32.astype(mx.bfloat16)
    return {
        "group_size": group_size,
        "max_abs_err_f32": float(mx.max(mx.abs(delta)).item()),
        "rmse_f32": float(mx.sqrt(mx.mean(delta * delta)).item()),
        "bf16_exact_frac": float(mx.mean((got_bf == target_bf).astype(mx.float32)).item()),
        "max_abs_err_bf16": float(mx.max(mx.abs(got_bf.astype(mx.float32) - target_bf.astype(mx.float32))).item()),
    }


def _save_atomic(path, tensors):
    tmp = str(path) + ".tmp.safetensors"
    mx.save_safetensors(tmp, tensors)
    os.replace(tmp, path)


def convert(src, dst, max_check_tensors=16, verify_only=False, group_size=128):
    src, dst = Path(src), Path(dst)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    mapping = index["weight_map"]
    filtered = {k: v for k, v in mapping.items() if not is_vision_tensor(k) and "00004-of-00004" not in v and (src / v).exists()}
    modules = sorted({k.rsplit(".", 1)[0] for k in filtered if k.endswith(".weight_packed")})
    report = []
    if verify_only:
        by_shard = {}
        for prefix in modules[:max_check_tensors]:
            by_shard.setdefault(filtered[prefix + ".weight_packed"], []).append(prefix)
        for shard, prefixes in sorted(by_shard.items()):
            tensors = mx.load(str(src / shard))
            for prefix in prefixes:
                report.append({"module": prefix, **check_module_parity(tensors[prefix+".weight_packed"], tensors[prefix+".weight_scale"], tensors[prefix+".weight_offset"], group_size=group_size)})
            del tensors
            mx.clear_cache(); gc.collect()
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "conversion_parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(set(filtered.values()))
    output_map = {}

    def _load_cross_shard(key, current_shard, current_tensors, aux_cache):
        if key in current_tensors:
            return current_tensors[key]
        other = filtered[key]
        if other not in aux_cache:
            aux_cache[other] = mx.load(str(src / other))
        return aux_cache[other][key]

    for si, shard in enumerate(shards, 1):
        tensors = mx.load(str(src / shard))
        aux_cache = {}
        out = {}
        for name, value in tensors.items():
            if name not in filtered or is_vision_tensor(name):
                continue
            if name.endswith(".weight_packed"):
                prefix = name[:-len(".weight_packed")]
                sc = _load_cross_shard(prefix + ".weight_scale", shard, tensors, aux_cache)
                bi = _load_cross_shard(prefix + ".weight_offset", shard, tensors, aux_cache)
                if len(report) < max_check_tensors:
                    report.append({"module": prefix, **check_module_parity(value, sc, bi, group_size=group_size)})
                out[prefix+".weight"] = repack_u8_nibbles_to_mlx_u32(value)
                scales, biases = replicate_gs256_to_mlx(sc, bi, group_size=group_size)
                out[prefix+".scales"], out[prefix+".biases"] = scales, biases
            elif name.endswith((".weight_scale", ".weight_offset")):
                continue
            else:
                out[name] = value
        outfile = f"model-{si:05d}-of-{len(shards):05d}.safetensors"
        _save_atomic(dst / outfile, out)
        for name in out:
            output_map[name] = outfile
        del tensors, aux_cache, out
        mx.clear_cache(); gc.collect()
    total = sum((dst / p).stat().st_size for p in set(output_map.values()))
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": output_map}, indent=2) + "\n")
    config = json.loads((src / "config.json").read_text())
    config.pop("vision_config", None)
    quant = {"group_size": group_size, "bits": 4, "mode": "affine"}
    config["quantization"] = quant
    config["quantization_config"] = quant
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for p in src.iterdir():
        if p.is_file() and (p.name.startswith("tokenizer") or p.name in {"generation_config.json", "chat_template.jinja", "LICENSE", "USAGE_POLICY.md"}):
            shutil.copy2(p, dst / p.name)
    (dst / "conversion_parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--verify-only", action="store_true"); ap.add_argument("--max-check-tensors", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=128, choices=(64, 128))
    args = ap.parse_args()
    convert(args.src, args.dst, args.max_check_tensors, args.verify_only, args.group_size)

if __name__ == "__main__":
    main()
