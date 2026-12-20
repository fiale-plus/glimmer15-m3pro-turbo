# Technical report: native Muse Glimmer 1.5 on M3 Pro

**Result.** Direct execution of Meta’s packed QAT weights reaches **9.24 tok/s** in native AR and **27.27 tok/s** in the fixed-`K=7` mixed DFlash-2 run. Exact-prefix restart reuse cuts measured 16K time to first token from **190.959 s to 0.921 s**, but it does not speed up an unrelated cold prompt. The AR and DFlash gates pass; the projection gate is YELLOW and the combined persistence/KV/adaptive gate remains NOT PASSED.

## Setup and measurement boundaries

The measured host was an Apple M3 Pro with 36 GiB unified memory; native hardware gate reports say macOS 27.3. See the [build and model setup](../README.md#quick-start). The native target maps the three original text shards read-only into Metal without copying or repacking. Their combined size is **14,364,880,008 bytes (13.38 GiB)**, excluding the vision shard, assistant, KV, and working buffers. Meta’s 30B family label refers to the multimodal checkpoint; its [upstream card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) lists about 29.6B parameters including vision. The text linear matrices plus token embedding account for roughly 27.85B weights, not all of them streamed on every AR token.

Keep these measurements separate: projection-only GPU elapsed time (M0); native or GGUF decode wall rate with the prefill prediction excluded (M2); TTFT including prompt work but excluding engine construction and a separate warm-up (M3 CLI); and median per-task client decode in the 60-task run. M1 timing excludes model/PSO setup but can include lazy page-in. Swap is an incremental host measurement, not proof of no pre-existing swap. Process RSS excludes Metal-managed residency. Do not compare it directly with another runtime’s total footprint.

## Dense roofline and the Track A cliff

For `M` target positions in a projection pass, a first-order bound is

```text
T_linear(M) >= max(W/B, 2*N*M/P)
M* = W*P/(2*N*B)
R_decode ≈ (1 + τ_draft) / (T_draft + T_verify + T_other)
```

`W` is active packed linear bytes, `B` effective weight-streaming bandwidth, `N` active linear weights, and `P` useful compute throughput. The active set is the trunk projections plus `lm_head` (not the whole embedding table). M0 counted **26,508,558,336** weights across **417** projections and **13,668,475,392 bytes (~13.67 GB)** with Q4 codes plus FP16 scales and offsets. The arithmetic model counts each multiply-add as two FLOPs and excludes attention, synchronization and cache traffic. If we plug the measured M0 M1 bandwidth and M16 useful throughput into the simple bound, `M* ≈ 8.82` rows. That is an illustrative knee, not a fitted crossover: those rates come from different kernels, and padded work, register pressure and K-split reductions change with width. `K` is the proposed draft length, `M=K+1` includes the anchor for full-width verification, and `τ_draft` excludes the bonus token.

Track A uses a Glimmer-capable `llama.cpp` build at `e09483ccbf39153b8b8825586cb5d0bf7006d7dc`, with prebuilt target/draft GGUF and `draft-dflash`. The [sweep](../results/track_a_sweep_20261219T082830_198505Z.md#L5-L17) found mixed **8.24 tok/s** AR and a best speculative arm of **21.40 tok/s** at K7 (`τ=3.13`); K15 raised `τ` to **3.84** but reduced throughput to **17.89 tok/s**. The sweep **failed** its gate, and K7 matched AR verbatim on only **3/6** prompts in that baseline. The separate [prefill sweep](../results/track_a_prefill_20261219T084608_182633Z.md#L5-L13) passed: FP16 4K/16K were **91.33/88.47 tok/s**; hybrid was **91.67/88.65 tok/s** with matching eight-token outputs for the tested input lengths.

The **roughly +74 ms** cliff is visible when converting aggregate `predicted_seconds / n_drafts` from M8 (**194.1 ms**) to M12 (**268.7 ms**); M16 stays close (**271.6 ms**). This is an aggregate round-time proxy, not isolated GEMM latency ([raw counters](../results/track_a_sweep_20261219T082830_198505Z.json#L9538-L9545); [M12](../results/track_a_sweep_20261219T082830_198505Z.json#L12240-L12247); [M16](../results/track_a_sweep_20261219T082830_198505Z.json#L15098-L15105)). The source-level explanation is the **`RT=1 → RT=2`** step inside the eligible few-row MMA path, not necessarily a conventional `mul_mv → mul_mm` switch. `ggml-metal-common.cpp` chooses one vs. two eight-row tiles, `ggml-metal-ops.cpp` dispatches the eligible MMA path first, and `kernels/mul_mv_mma.metal` reuses dequantized weights across row tiles before reducing K slices. The large-FFN heuristic increases reduction scratch from **8 to 16 KiB** and adds accumulator work and register pressure. The aggregate data is consistent with that explanation, not a GPU dispatch capture or a quantified decomposition of the cliff. A pipeline trace at the boundary, separating draft and target execution, is the follow-up test.

## M0 — packed projection kernels

[`shaders/frac_q4.metal`](../shaders/frac_q4.metal) evaluates `(q + offset) × scale` in FP32, feeds FP16 MMA operands and accumulates FP32. The sweep tries SIMD-group counts, output panels, K splits and reduction strategies, packed loads and metadata gathering. At M12 the second tile handles only four real rows. [`bench_frac_q4`](track_c_m0.md) checks each candidate against a full-output CPU reference before timing and rechecks the winner over the tensors it timed. It uses NaNs and output canaries to catch unwritten or overrun stores. Untimed eviction over a disjoint 60 MiB weight range and layer rotation limit hot-weight effects. Weighted GPU medians use Metal commit feedback, one projection at a time; effective GB/s counts weight bytes, not DRAM-counter traffic.

| M | Weighted GPU time (ms) | Effective GB/s | Useful TFLOP/s |
| ---: | ---: | ---: | ---: |
| 1 | 101.55 | 134.60 | 0.522 |
| 8 | 121.36 | 112.62 | 3.495 |
| 12 | 189.47 | 72.14 | 3.358 |
| 16 | 184.12 | 74.24 | 4.607 |

Source: [M0 `weighted`](../results/m0_gate.json#L28564-L28597). Final result **YELLOW**: M1/M8 passed the performance thresholds; M12/M16 did not. Worst NRMSE was at most **2.16e-4** and minimum cosine at least **0.99999997** at the reported precision. The fact that M16 beats M12 here is not evidence that larger blocks always decode faster.

## Track B — MLX conversion and reference

[`convert_qat_to_mlx.py`](../tools/convert_qat_to_mlx.py) repacks the original nibble values and splits each 256-weight group into two 128-weight affine groups with identical metadata. This is lossless **in code space**; folding the fractional offset into FP16 `bias = offset × scale` and dequantizing in FP16 are not bitwise lossless. The sampled FP32 comparison RMSE peaks at **3.9982e-5** (`lm_head`); the worst sampled transformer projection is **4.3542e-6**. MLX 0.32.1 could misread non-contiguous metadata from `mx.repeat` during `mx.dequantize`; the converter forces both repeated tensors contiguous. See the [conversion checks](../results/track_b_parity/conversion_parity_report.json) and [model card](HF_MODEL_CARD.md) for hashes, export size and interpretation of Meta’s re-quantization warning.

W4A16 and W4A8 match all **24** saved greedy IDs; they measure **8.84** and **8.53 tok/s**, respectively, with different logits (cosine **0.997896**). The native M1 golden output matches the same 24 IDs. Neither artifact demonstrates 24-token parity with `llama.cpp` on that fixture. W4A8 here is a reference activation path, not how the native Metal engine verifies drafts.

## M1 and M2 — native inference and transactional DFlash-2

M1 encodes the 52-layer AR pass, final normalization, vocabulary projection and GPU argmax in one Metal 4 command buffer. The runtime keeps FP32 residuals and accumulators; projection inputs and reference KV use FP16. Sliding layers use an absolute-position RoPE and ring; global layers use linear slots. Staged K/V protects earlier queries at sliding-ring wrap. M1 passed hidden/logit and wrap checks plus the greedy fixture. Use the [current rerun](../results/m1_gate.md#L3-L24): **9.23582 tok/s AR** and **88.0603 tok/s 4K prefill**, not historical runs.

M2 captures committed target taps at layer inputs **1, 13, 25, 37, 49**. The assistant projects features into its own committed K/V ring. Within a draft block, the raw anchor embedding and noise embeddings enter a **non-causal** attention path: the left window bound still applies but noise positions to the right of a query remain visible. The selector extracts unary top-16 candidates then walks adjacent codebook edges greedily from the actual anchor, not with Viterbi. Target verification reads old ring state plus staged new rows and commits only consumed inputs; the terminal target token remains the next pending anchor. Rejected rows are never written into the live cache, including on wrap.

The acceptance bug was in `df_top16`. For each tile of **1,024 logits** there are eight **128-logit** shards but only **four SIMD groups** in the **128-thread** workgroup. The old kernel populated four lists and merged eight. The fix assigns two shards to each SIMD group and fills all eight lists. A GPU-vs-CPU regression places the winning logits specifically in the previously omitted half. The [M2 implementation notes](track_c_m2.md#drafter-acceptance-audit) record the oracle and tap alignment checks.

| FP16 native arm | Mixed tok/s | Tool tok/s | Draft / verify wall (ms, mixed) | Emitted / round (mixed) |
| --- | ---: | ---: | ---: | ---: |
| AR | 8.79 | 8.56 | 0 / 113.83 | 1.00 |
| K7 | 27.27 | 43.73 | 22.06 / 130.99 | 4.17 |
| K15 | 20.70 | 47.21 | 32.76 / 197.17 | 4.76 |
| Adaptive | 26.39 | 41.97 | 22.64 / 136.39 | 4.20 |

The [M2 gate](../results/m2_gate.md#L5-L41) passed. K7 was **27.4%** faster than the archived Track A K7 arm by summed decode tokens / summed decode wall time. It reached **31.05/30.62 tok/s** on the 1K/4K coding prompts. The comparison shares prompt IDs, a 256-token cap, EOS and greedy settings, not weight or KV formats (GGUF Q4_K + hybrid KV vs. official packed target/assistant + FP16 KV). K7, K15 and adaptive each match native AR on **5/6** prompts despite passing the golden comparison. Different kernel accumulation orders are a plausible source of divergences, not an established explanation for each mismatch.

## M3 — SSD persistence, global KV and the HTTP interface

`GLPC0001` stores committed IDs, absolute position, valid global rows and ring slots, a flushed-taps marker and optional anchor/logits. Reuse starts from the fully matching live sequence or the longest exact RAM/SSD checkpoint, never by rewinding a sliding ring. Canonical prefill makes checkpoint boundaries stable inside an absolute tile. A checksum, compatibility fingerprint and atomic rename protect against corrupt or incompatible snapshots. Cache files are local state, not portable model artifacts. See [layout and consistency](track_c_m3.md#cache-layout-and-consistency) for eviction, cache privacy and opt-out details.

| Restart arm | Cold → restored TTFT | TTFT ratio | Restore only | Snapshot |
| --- | ---: | ---: | ---: | ---: |
| 4K | 45.676 → 0.800 s | 57.1× | 103.7 ms | 135.04 MiB |
| 16K | 190.959 → 0.921 s | 207.3× | 129.7 ms | 183.83 MiB |

These CLI `q4_qat` tests start new processes but leave the OS file cache intact. The saved prefix is followed by a fixed 64-token suffix, and restored continuations match cold output IDs and byte-level state digests. The speedup is end-to-end TTFT for these matched prompts, not SSD bandwidth or arbitrary conversation acceleration.

`q4_qat` stores packed values, a scale and a fractional offset for each global KV group; sliding target KV remains FP16. Global allocation drops **104.00 → 32.50 MiB** at the parity test allocation. The 1K fixture has cosine **0.99930575**, an exact greedy prefix **29/65** and decode **28.09 → 27.13 tok/s**; 4K has **0.99725945**, **65/65** and **19.68 → 23.00 tok/s**. At 32K global Q4 occupies **130 MiB**, saving **286 MiB** of global allocation vs. FP16 — not a whole-process saving. The 32K run prefilled **32,704** tokens in **420.46 s** and ran the final **64** decode steps at **27.78 tok/s** with **0.00 MiB** incremental swap. It does not establish sustained multi-turn generation there.

[M3](../results/m3_gate.md) is **NOT PASSED**: KV fidelity is workload-dependent; FP16 adaptive missed the mixed threshold and regressed against fixed K7 on coding. The persistence, corruption handling and loopback HTTP sections passed. Daily use: start with fixed K7, FP16, greedy temperature and explicit low reasoning. Keep FP16 through 16K; optionally test Q4 at 32K+ for bandwidth, not as a claimed accuracy-neutral crossover. Temperature above zero bypasses DFlash-2. Keep the system/tool/repository prefix stable, and reserve generation headroom.

## 60-task showdown — model outcomes vs. user-visible latency

The [saved client summary](../results/eval60_glimmer15_adaptive_q4kv.jsonl#L61) records an adaptive `q4_qat` run, not the recommended FP16 configuration. The selected coding and tool tasks are a held-out-style check on practical use, separate from the kernel/gate prompts; the archive is not proof of training-data decontamination or a full independently blinded protocol. It contains outcomes, not a paired Qwen or llama.cpp arm.

| Subset | Passes | Median TTFT | Median client decode |
| --- | ---: | ---: | ---: |
| HumanEval+ | 25/30 | 3.3079 s | 37.17 tok/s |
| BFCL v3 | 29/30 (96.7%) | 8.6133 s | 44.17 tok/s |
| Overall | 54/60 | 6.4414 s | 40.58 tok/s |

Overall aggregate client decode was **38.14 tok/s**, with **747.46 s** summed wall time. The median client decode rate describes generation, not elapsed time to complete a task. The raw per-task log is the reproducible record; a standalone runner, frozen external data manifest and grading environment for that run are not in this checkout. Do not infer paired superiority from the score.

## Colab L4 pilot — what recall says, and what it doesn’t

The [local clean-room validation](../results/dflash_distill/val_recall16_baseline.json#L1-L70) logged recall@16 **82.386%**, unary top-1 **59.070%** and selector top-1 **58.174%** over **5,138** legal positions. Recall declines from **99.06%** at position one to **69.94%** at position seven: the selector cannot recover a token missing from its candidate set. The recall-to-selector gap is also large, so candidate ranking is not the only possible constraint. These position statistics use legal anchors; rollout `τ=2.8112` uses **196** visited rounds and requires consecutive accepted proposals. Do not read position-level recall as acceptance, answer accuracy, or a Metal throughput forecast.

The [pilot summary](../results/dflash_distill/colab_pilot_v1/summary.json) verifies Step-0 parity on **four** native traces. The separate pilot baseline has recall@16 **82.406%** and the same rollout `τ`; best step was **0**, history contains only Step 0, `Δτ=0`, and nothing was exported. The stated **1.03 CU** cost is not recorded in the supplied pilot summary or training log; it needs the billing capture before it can be cited as measured. The architecture audit recommends at most **4 CU** for a follow-up, frozen independent validation, and continuation only if **held-out `Δτ ≥ 0.15`** translates to **at least 5% native Metal coding throughput gain without a quality regression**. These are decision thresholds, not observed gains.

## Replay recipe

Run in the source checkout after the [Quick Start](../README.md#quick-start). Install NumPy for Python gates and add `mlx==0.32.1` for the optional conversion/oracle path. The full tests are hardware runs; keep other GPU workloads idle. Preserve the published reports before rerunning scripts that overwrite them.

```bash
# Track A: obtain the matching Glimmer-capable llama-server checkout and GGUF
# target/draft separately; point these placeholders at your local files.
python3 tools/measure_track_a.py --mode sweep --hybrid-kv \
  --server /path/to/llama-server --model /path/to/target.gguf \
  --draft-model /path/to/assistant.gguf --dflash-type draft-dflash \
  --results-dir /tmp/glimmer15-track-a
python3 tools/measure_track_a.py --mode prefill \
  --server /path/to/llama-server --model /path/to/target.gguf \
  --results-dir /tmp/glimmer15-track-a

# Track B: run on Apple Silicon in the optional MLX Python environment.
MLX_MODEL=~/Models/muse-glimmer-1.5-mlx-q4gs128
python3 tools/convert_qat_to_mlx.py --src ~/Models/muse-glimmer-1.5-int4 \
  --dst "$MLX_MODEL" --group-size 128
IDS=$(python3 -c 'import json; print(",".join(map(str,json.load(open("results/track_b_w4a16_vs_w4a8.json"))["prompt_ids"])))')
for mode in w4a16 w4a8; do
  python3 tools/mlx_glimmer_oracle.py --model "$MLX_MODEL" --tokens "$IDS" \
    --act-quant "$mode" --max-tokens 24 --dump-golden "results/golden_${mode}.npz"
done
python3 tools/dump_dflash_taps.py --model "$MLX_MODEL" --tokens "$IDS" \
  --out results/dflash_taps_w4a16.npz

# Track C: pinned prompt fixture and Track A sweep JSON needed for full M2/M3.
ctest --test-dir build --output-on-failure
build/bench_frac_q4 --model ~/Models/muse-glimmer-1.5-int4 --out /tmp/glimmer15-m0.json
python3 tests/test_m1_golden.py
python3 tests/test_m2_dflash.py --correctness-only
python3 tests/test_m2_dflash.py
python3 tests/test_m3_milestone.py
```

For M2/M3 retain `results/track_a_prompt_token_ids.json` and the archived Track A sweep; the [M2 notes](track_c_m2.md#telemetry-and-comparison) explain independent prompt regeneration and hash checking. For the pilot, follow the [offline trace and replay guide](../tools/dflash_distill/README.md); use the launcher’s `--plan` for a no-allocation preview. Record model revisions, shard identities, software versions, memory pressure, and warm-up policy for new comparisons. Optimize practical cache hit coverage and cold prefill before tuning for another isolated decode headline.
