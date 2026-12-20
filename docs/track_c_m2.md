# Track C M2: native DFlash-2

```sh
cmake --build build -j
ctest --test-dir build --output-on-failure
python tests/test_m2_dflash.py --correctness-only
python tests/test_m2_dflash.py                    # full sweep and m2_gate.{json,md}
python tests/test_m1_golden.py                    # M1 regression gate
build/bench_frac_q4 --model ~/Models/muse-glimmer-1.5-int4 --out /tmp/frac_q4_regression.json
```

Example: `build/glimmer15_cli --tokens 200000,123 --max-tokens 24 --spec-mode dflash --draft-k adaptive`. Add `--assistant DIR` for a non-default assistant location. `--draft-k 7` and `15` pin the width; `--dflash-fixed-block16` always drafts 15 candidates on speculative rounds, then verifies at the selected width. With no `--spec-mode`, the CLI remains autoregressive.

## Graph and cache

- Target captures `[row, tap, hidden]` in the GPU workspace, with taps at the inputs to layers 1, 13, 25, 37, 49. The target prefill dumper presents separate tensors in absolute token order. Only committed taps are sent through the assistant's `fc`, unshifted `hidden_norm`, and per-layer K/V projections. Prefill injection is chunked; accepted rows can be injected alongside the next draft in a single submission. AR rounds in adaptive mode accumulate taps until injection or the buffer fills.
- Draft inputs are the anchor and mask token 201818, using raw shared embeddings. The checkpoint has no separate embedding norm or scale. The five assistant blocks use left-padded dynamic convolutions on both sides of the attention and MLP, half-split RoPE and non-causal attention: the left edge slides, but all noise rows to the right stay visible. Committed assistant K/V uses a 40 MiB BF16 ring; noise K/V lives in a separate scratch buffer. The implementation uses the existing FP16 MMA interface with FP32 accumulators, reads unquantized weights as BF16, and has no activation INT8 quantization.
- The draft head uses the shared packed projection with no target multiplier or softcap. The GPU extracts exact top-16 sets (lower token ID wins unary ties), gathers only codebook rows required by the adjacent positions, and follows the reference greedy lattice walk from the actual anchor. It does not globally optimize a Viterbi path or use a sampling threshold.
- Target verification keeps all speculative K/V in per-layer FP16 staging (832 KiB for 16 rows across 52 layers). Attention reads old K/V directly from the ring and reads current-block K/V from staging. After the GPU returns one argmax per row, the host commits only the consumed input prefix, including the anchor. Rejected slots are not written, even at wrap. The last emitted token is the *next* pending anchor, including when EOS or the output cap ends the run. Verification at widths below 8 or between 8 and 16 uses the next padded MMA tile, never treating padded rows as tokens. Forced-transaction tests byte-audit the relevant KV slots before and after the commit.

## Drafter acceptance audit

The initial implementation was losing candidates in `df_top16`. Each 1,024-logit tile requires eight 128-logit shards, but the 128-thread workgroup contains only four SIMD groups. The initial kernel filled four lists and merged eight. The fixed kernel assigns two shards to each SIMD group and initializes all eight lists. A GPU-vs-CPU regression now places the highest logits in the previously skipped half of each tile.

The audit checked the raw shared embedding against `get_tok_embd`/`build_layers`, the tap-to-position alignment against `process()`/`dp.pos0`, K normalization before absolute RoPE, and the per-query lower SWA bound with no future mask. `df_conv_in`/`df_conv_out_add` were checked against `base[side,tap,channel] + dynamic[row,side,tap,channel/16]` and a zero left pad. The selector uses `unary + dot(predecessor[actual_previous_id] * gate[row], successor[candidate_id])` and the greedy row-by-row walk in `common/speculative.cpp`, not Viterbi. `ctest` checks attention, wrapped absolute positions, the convolution, the complete top-16 merge and the anchor walk.

A separate MLX+NumPy reference (`python tools/dflash2_mlx_oracle.py --draft-k 15`) matched native activations and logits on the golden prompt (M=8 logit cosine 0.99999803), localized the discrepancy to the candidate IDs, and provides an independent expected first draft for both widths. An isolated Track A layer-offset A/B with the old selector left tool K7 τ unchanged (~1.57); it was not the cause. The production taps stay `[1,13,25,37,49]`, with each token's features injected into its own absolute slot. The engine now checks that the assistant context plus pending committed taps exactly equals the target prefix length before drafting.

## Telemetry and comparison

`decode_tok_s` counts tokens emitted after the first token (which is predicted by prefill). `n_drafted` counts generated candidates; `n_proposed` excludes candidates truncated before verification. `tau_draft` is accepted drafts per speculative round, and `survival_per_pos.S_0` is first-position survival. The terminal `S_K` is zero. EOS and output-budget truncation count only emitted tokens. Draft time includes injecting any pending committed taps; verify wall time includes target submission and the prefix commit. AR-only rounds count toward aggregate round time, not toward the survival denominator.

The controller keeps an EWMA (`α = .125`) each for committed tokens and elapsed wall time per width, selects by their ratio, and switches only after eight rounds of dwell and a 5% advantage. Every 32nd round probes a different width.

Track A's sweep archive contains **completion** IDs plus prompt hashes, not the prompt IDs themselves. `results/track_a_prompt_token_ids.json` was reproduced with `tools/measure_track_a.py::prepare_prompt` and the same local `llama-server` tokenizer/template endpoints. The gate checks every prompt and warmup hash against each archived arm before measuring. The comparison shares the exact prompt IDs, output cap and greedy settings but not storage format: Track A used GGUF Q4_K and hybrid target KV. Its assistant GGUF advertises tap indices `[2,14,26,38,50]`; this milestone follows the packed checkpoint IDs and golden tap fixture `[1,13,25,37,49]`.
