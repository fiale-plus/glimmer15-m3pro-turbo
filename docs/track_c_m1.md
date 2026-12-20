# Track C M1: native Metal 4 inference

Requires an Apple Silicon Mac with Metal 4, a Metal compiler, and the original
`fractional_q4` gs=256 text checkpoint. Shards 1–3 are mapped read-only and
bound to Metal without copying. No vision weights, tokenizer, or server are used.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/glimmer15_cli --tokens 200000,123,456 --max-tokens 24
./build/glimmer15_cli --bench-prefill 4096
python tests/test_m1_golden.py  # needs NumPy; writes results/m1_gate.{json,md}
```

The decode path encodes all 52 layers, final norm, vocabulary projection, and
GPU argmax into one MTL4 command buffer. The CPU waits once and reads only the
winning token unless logits were requested. Decode uses the per-shape M0 GEMV
winners. Prefill uses 32-token chunks with a transposed activation tile, and the
M0 M16/M8 winners for tails; a one-token tail uses GEMV. Only the last prompt
token needs a vocabulary projection. Residuals, reductions, and projection
accumulators use FP32, with FP16 projection inputs and FP16 K/V storage.

Each layer's KV is an array of `[slot][K/V][KV head][head dim]` FP16 values.
The 39 SWA layers use 2048-slot rings and absolute positions for RoPE; the 13
global layers are linear with no RoPE. The current chunk's K/V is staged until
attention completes, so early queries at a ring boundary never read entries
prematurely overwritten by later tokens. `reset()` invalidates the logical
sequence without clearing storage. Rollback across SWA eviction will require
preserving the evicted entries; M1 does not implement rollback.

`--dump-golden DIR` writes little-endian FP32 files: `[prompt length, 6656]`
layer states and final hidden state, and `[202048]` transformed final logits.
`--dump-logits DIR` stores only logits. `--dump-layer-inputs DIR` records the
input residual at layers 1, 13, 25, 37, and 49 (the corresponding `Capture`
flags are available in `src/engine.h`). `--prefill-split N` separates the first
N tokens into a non-final prefill call without resetting KV or evaluating logits.

`--bench-prefill N` starts with empty KV and counts 16 actual decode forwards
by default, not the token predicted by prefill. Throughput and TTFT exclude
model initialization (`init_ms`) but include lazy mmap page-in and Metal waits;
`prefill_gpu_ms` and `decode_gpu_ms` are also provided. The full gate tests 128
AR forwards, cold 1K and 4K prefill, exact 24-token greedy parity, per-token
hidden cosine, and SWA wrap at 2052 tokens (one call vs. split after 2047).
