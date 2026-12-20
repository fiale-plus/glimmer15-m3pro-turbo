# Track C · Milestone 0

Build and run on macOS 26+ with the Metal 4 SDK and an Apple GPU:

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bench_frac_q4
./build/bench_frac_q4 --model ~/Models/muse-glimmer-1.5-int4 --out results/m0_gate.json
```

This is a projection-only benchmark, not a model runner. The loader allowlists language shards before opening any safetensors, and Metal uses read-only mmap-backed weights without copying or repacking. FP32 dequantization is `(q + offset) * scale`; the MMA path converts the result to FP16 for the register operands and accumulates in FP32. For M12, the second tile loads and stores only four real rows.

Every variant must pass a full-output CPU reference check on the primary tensor of all six shapes before timing starts. The winning variant for each `(M, shape)` is checked again on every tensor it timed. An unwritten output remains NaN; writes past the logical output are checked with a trailing canary. Invalid or incomplete runs exit nonzero instead of writing a new gate report.

Timed samples rotate through eight layers per projection (both names for paired projections). `lm_head` is unique. Every dispatch follows an untimed GPU sweep over a disjoint 60 MiB weight range to avoid hot-cache reuse, especially for K/V. Effective bandwidth counts packed weights plus scales and offsets; it is not a hardware DRAM traffic counter. GPU time comes from Metal 4 commit feedback for one command buffer per projection. Wall time includes encoding, submission and waiting for feedback, but excludes eviction. The Astra gate uses the multiplicity-weighted GPU medians; the separate wall projection assumes one synchronous submission per projection and is not an end-to-end inference latency estimate. `INCONCLUSIVE` means none of the specified GREEN, YELLOW or RED predicates fired.

The native sweep covers all requested NSG/BN/BK/reduction settings, plus two GEMV metadata load strategies and two MMA packed-weight load widths. For independent-output MMA, BN is the width of each SIMD group's panel; for K-split MMA, one BN-wide panel is shared by the threadgroup. K-split uses up to 4 KiB for the in-threadgroup FP32 reduction.

## M3 Pro result

| Sweep | M1 GB/s | M8 TFLOP/s | M12 TFLOP/s | M16 TFLOP/s | Astra |
|---|---:|---:|---:|---:|---|
| [Baseline](../results/m0_baseline.json) | 131.01 | 2.94 | 2.99 | 4.09 | INCONCLUSIVE |
| [Round 1](../results/m0_tune1.json): packed load + SIMD shuffle | 131.64 | 2.49 | 2.50 | 3.52 | RED |
| [Round 2](../results/m0_tune2.json): hoist metadata, remove redundant panel bounds | 129.51 | 3.34 | 3.15 | 4.37 | YELLOW |
| [Final / round 3](../results/m0_gate.json): sweep vector W loads without shuffles and GEMV metadata gathering | 134.60 | 3.49 | 3.36 | 4.61 | YELLOW |

Final worst-case NRMSE was `2.16e-4` rounded up, minimum cosine was `0.99999997` rounded down, and swap use did not increase. M16 is the closer of the two remaining misses: 184.12 ms versus 168 ms.

The JSON parser in `src/json_mini.h` comes from the [Apache-2.0](licenses/qwen4-Apache-2.0.txt) `qwen4-m3pro-turbo` reference project; the benchmark does not depend on its engine or shaders.
