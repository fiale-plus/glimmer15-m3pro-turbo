---
layout: default
title: "Stable Prefix → Fly | fiale+"
description: "What native Metal 4, speculative decoding, and exact-prefix restore do for a dense local coding model on a 36 GiB M3 Pro."
permalink: /lab/glimmer15-m3pro-turbo/
---

# Stable Prefix → Fly: running Glimmer 1.5 on an M3 Pro

**27.27 tokens/s on mixed greedy decode. 88.06 tokens/s on a cold 4K prefill. 0.921 seconds warmed-engine CLI TTFT when a new process restores a matching 16K prefix (excluding engine construction and warm-up).** All three are real measurements on a 36 GiB M3 Pro, but they describe different phases of inference. The difference matters much more to my daily workflow than any one of the numbers.

[Glimmer 1.5 Turbo](https://github.com/fiale-plus/glimmer15-m3pro-turbo) is a small native runtime for Meta’s dense Muse Glimmer 1.5 30B model. I built it for the kind of local session where I keep a repository open, change my mind, and ask another question without replacing all the context. If your workload is a queue of short, unrelated requests, I’d point you at a different setup. This one earns its keep when the project stays put.

## Start with the weights, not a conversion

The runtime opens Meta’s original text shards directly. There’s **13.38 GiB** of mapped target weight files, with no vision shard. It’s C++20 and Objective-C++ around Metal 4; MLX, PyTorch and llama.cpp aren’t linked into inference. The HTTP wrapper uses a separate Python helper to apply the chat template and tokenize the request. That detail matters: native inference doesn’t mean every part of serving is written in Metal.

Meta’s quantization-aware training produced a particular grid of 4-bit values. The native kernel reads those codes and their metadata in place instead of dequantizing the whole model or asking a converter to round the weights again. An optional MLX export exists for reference and experimentation. It preserves the codes and duplicates metadata across smaller groups to fit MLX’s layout, with FP16 rounding in the affine representation. It’s a companion artifact, not a required middle step.

Mapping the file avoids an extra copy. It doesn’t make the weights free to read. A dense model still needs to touch the active projections every autoregressive step, and that set is about **13.67 GB** before attention and cache traffic. The single-row projection sweep reached **134.60 GB/s** effective, counting packed weights and their metadata. The end-to-end AR rerun reached **9.24 tokens/s**. Those aren’t competing bandwidth measurements; the first is a controlled projection benchmark, the second is what the complete native generation path delivered.

## Why a wider guess can make decode slower

The official DFlash-2 assistant proposes a block of tokens. The target checks it in a batched pass, and the runtime commits only the consumed prefix of that pass. Rejected guesses don’t overwrite the live KV ring. Unlike the causal target, the drafter can look right within the noise block; preserving that attention behavior was part of making the port faithful.

One bug was deceptively simple. The candidate filter had eight logit shards to cover and four SIMD groups with which to cover them. It wrote four lists and merged eight. If the correct candidate lived in the skipped half, the selector never saw it. The fix gave each SIMD group two shards; the regression test deliberately hides the winners in the previously skipped half. Before trying to train a better drafter, make sure the current one is allowed to see its own candidates.

The other lesson was to choose the block width using elapsed time, not just acceptance. In the baseline llama.cpp build, the mixed sweep showed a **roughly 74 ms** round-time jump moving past the first row tile. The implementation points to one versus two MMA row tiles, with more accumulator and reduction work; the timing data alone doesn’t identify how much time each part contributes. A longer draft can produce more accepted tokens and still lose if it pushes verification across that boundary.

Fixed **K=7** was the useful mixed operating point: **27.27 tokens/s**, versus **21.40** for the measured llama.cpp arm. That’s **+27.4%** on matched prompt IDs, not an identical-format backend shootout: the baseline used GGUF and hybrid KV, and the native test used Meta’s packed weights and FP16 KV. Across the 6 sweep prompts, every speculative arm matched native AR exactly on **5/6** prompts, diverging late (token 232) on `code_review_1k`. On the individual **1K and 4K** coding prompts, K7 gave **31.05 and 30.62 tokens/s**. The JSON tool-call prompt liked **K=15**, reaching **47.21 tokens/s**. I wouldn’t use one tool prompt to pick my coding default.

## The prefix matters more than the kernel trophy

Cold prefill still dominates a big repository prompt. The native **4K** prefill rerun was **88.06 tokens/s**, and faster decode doesn’t change how long the model spends reading that prompt. What does help is not reading it again. The server can resume a matching live sequence or restore a checkpoint in RAM or on SSD and process only the changed suffix.

For the SSD test, I saved a Q4-KV prefix, started a new process, ran a separate warm-up, and compared a 64-token suffix continuation against a cold baseline (warmed-engine CLI TTFT, excluding engine construction). At **4K**, TTFT went from **45.676 s to 0.800 s**. At **16K**, it went from **190.959 s to 0.921 s**. The ratios are **57.1×** and **207.3×**, respectively. The restore operations themselves took **103.7 ms** and **129.7 ms**. The OS page cache wasn’t purged. The test checks both emitted IDs and the resulting state digest; the gain is skipped computation for a verified match, not a claim about raw SSD throughput.

This changes how I compose requests. Keep the system message, ordered tool definitions and repository brief stable. Put edits and the current question after that shared prefix. A visually similar prompt can tokenize differently, and once an early token changes, everything after it is outside the match. The cache is also not a shared artifact: it contains prompt IDs and inference state, so I keep it in a private directory. For a request I don’t want cached, I turn off both lookup and saving. When a session feels slow, I check how much of the prefix was restored before blaming decode. A miss means the target had to read the prompt again. Faster guessing after that point can’t repay time already spent on prefill.

## What I actually run

My starting preset is **FP16 KV**, fixed **K=7**, `--ctx 32768`, explicit `temperature: 0` and `reasoning_effort: "low"`. That is a context allocation, not permission to fill it with prompt tokens: leave room for the answer. Sampling at nonzero temperature currently bypasses the speculative path. The bare server has different defaults, so I pass the flags rather than relying on them. The service listens on loopback; I treat it as a desktop tool, not a network deployment.

I leave FP16 in place through **16K** and try global `q4_qat` only when bandwidth at longer context is the actual issue. In the 4K parity test, Q4 logit cosine fell to **0.99726**; the 1K greedy comparison shared just **29 of 65** tokens *before the first divergence*. That isn’t a count of wrong answers. The separate Q4 **32K** test reached **27.78 tokens/s** on the final **64 steps**; it isn’t a sustained multi-turn test and doesn’t benchmark the FP16 preset above. The native gates reported **0.00 MiB incremental swap** in the cited runs, not zero swap on the machine. The combined M3 gate didn’t pass. Persistence passed; KV fidelity and adaptive scheduling did not clear every check.

## What actually got done

The separate **60-task** client run passed **54/60**, including **29/30 (96.7%)** on the selected BFCL v3 tasks and **25/30** on HumanEval+. The **40.58 tokens/s** median client decode rate was recorded with adaptive drafting and Q4 KV, not my daily preset. The same run had a **6.44-second** median time to first token. Both numbers belong in the story: fast streaming doesn’t make the wait before it disappear, and a sampled benchmark subset isn’t a full evaluation of a model’s coding or tool-use ability.

There’s an interesting follow-up in draft training. Offline, the reference target token was present in the candidate set **82.39%** of the time across the validation positions, with recall falling at later draft positions. That highlights a limit of selector-only tuning: ranking cannot recover a token that isn’t there. The Colab L4 pilot reproduced the native drafts at Step 0, with **no improvement in held-out acceptance (`Δτ=0`)** and no exported assistant. The result is a working parity baseline, not a faster model.

I keep [Qwen4-35B-A3B](https://github.com/fiale-plus/qwen4-m3pro-turbo) alongside Glimmer. A sparse MoE activates only part of its routing network per token, while dense Glimmer has to run its full trunk. That’s a reason to consider the two for different jobs, not a claim that the published rates form a controlled comparison. Pick Qwen for the cold, unrelated questions. Give Glimmer the persistent coding session. The next measurement I want is time to a usable answer over a real afternoon of edits: how often the prefix survives, how much work is skipped, and where the wait moves next.

[Build instructions, benchmark artifacts, and technical report →](https://github.com/fiale-plus/glimmer15-m3pro-turbo)

<!-- WRITER PACK START — do not publish below this marker -->

## Writer pack: alternate heads and angles

| Outlet / angle | Headline | What to lead with |
| --- | --- | --- |
| Systems newsletter / Metal 4 | **Why Wider Drafts Lost: Verifying Dense Glimmer on Metal 4** | Start at the row-tile boundary and the `df_top16` coverage bug. Keep the round-time proxy separate from GPU-only projection measurements. |
| fiale+ / local-agent workflow | **Stable Prefix → Fly: A Mac Coding Session That Doesn’t Start Over** | Lead with the exact-prefix restart experiment and stable tool schemas. Make “same token prefix, page cache intact” part of the lede or deck. |
| Partner Mac/AI blog / comparative | **Dense 30B vs. MoE 35B-A3B on a 36 GiB M3 Pro: Two Workloads, Two Runtimes** | Compare where time goes, not who “wins.” Explain cold bursts vs. amortized repository sessions; no apples-to-apples speed or quality ranking was run. |

## Claims-to-evidence guardrails

Line numbers below refer to the local release evidence. Use the checked-in Markdown summaries where possible. If linking raw evidence publicly, confirm it was reviewed, sanitized and actually included by the [release checklist](PUBLISH_CHECKLIST.md). Values marked *derived* are simple calculations from the cited inputs.

| Allowed claim | Exact evidence and scope |
| --- | --- |
| Apple M3 Pro, 36 GiB; native measurements on macOS 27.3 | [Track A host JSON:4–8](../results/track_a_sweep_20261219T082830_198505Z.json#L4-L8) (`38654705664 / 2^30 = 36`); [M1:3](../results/m1_gate.md#L3), [M2:3](../results/m2_gate.md#L3), [M3:3](../results/m3_gate.md#L3). |
| 30B dense product name; C++20/ObjC++/Metal 4 and original `gs=256` text shards 1–3; 13.38 GiB on disk | Upstream `qat_quantization_spec.json:3,84`; [CMake:1–14](../CMakeLists.txt#L1-L14), [M1 architecture:3–5](track_c_m1.md#L3-L5). *Derived* from local upstream shard file sizes `5,365,367,904 + 5,325,425,088 + 3,674,087,016` bytes, confirmed with `wc -c` on `model-0000[123]-of-00004.safetensors`; divide by `2^30`. These are file sizes, not residency. |
| About 13.67 GB active projection bytes; 134.60 GB/s effective for M1 | [M0 JSON:28560–28570](../results/m0_gate.json#L28560-L28570); *derived* decimal GB. [Method:15](track_c_m0.md#L15) separates weight-byte accounting from hardware DRAM traffic. |
| Metal candidate filter: four SIMD groups, eight shards | [M2 notes:23](track_c_m2.md#L23); include both underfill and correction, not a change to the model weights. |
| Roughly +74 ms at the row-tile transition | *Derived* from [Track A JSON:9538–9545](../results/track_a_sweep_20261219T082830_198505Z.json#L9538-L9545) and [12240–12247](../results/track_a_sweep_20261219T082830_198505Z.json#L12240-L12247), `predicted_seconds / n_drafts`; the source diagnosis is documented in [the report](TECHNICAL_REPORT.md#dense-roofline-and-the-track-a-cliff). Not isolated kernel timing. |
| Native 9.24 tok/s AR; 88.06 tok/s 4K prefill | [M1:10–11,22–24](../results/m1_gate.md#L10-L24), current rerun; not one combined metric. |
| K7 27.27 vs. 21.40 tok/s (+27.4%); K7 31.05/30.62 on 1K/4K; K15 47.21 tool | [M2:19–22,33–40](../results/m2_gate.md#L19-L40). *Derived* percentage `100 × (27.27/21.40 − 1)`; fixed widths, prompt-specific numbers and different storage formats. |
| 4K/16K restart TTFT 45.676→0.800 s and 190.959→0.921 s; 57.1×/207.3×; restores 103.7/129.7 ms | [M3:62–66](../results/m3_gate.md#L62-L66), SSD into a new process, OS file cache intact. Byte-exact checks [M3:19–29](../results/m3_gate.md#L19-L29). |
| 32K allocation (`32768`), FP16 fixed K7 recommended, explicit `temperature: 0` and low reasoning | Final architecture audit `01MA89GEXBN6W52QQH92K31YDF.output.md:7–28` (local editorial source); [server flags/defaults:189–237](../src/server.mm#L189-L237), [request handling:264–271](../src/server.mm#L264-L271), [speculation decision:432–440](../src/server.mm#L432-L440). FP16 through 16K is a recommendation, not a measured crossover. |
| 4K cosine 0.99726 (rounded); 1K exact greedy prefix 29/65; 32K 27.78 tok/s on final 64 steps | [M3:57–61](../results/m3_gate.md#L57-L61); [long-run harness:126–134](../tests/test_m3_milestone.py#L126-L134). Overall failure [M3:3–13,34–39](../results/m3_gate.md#L3-L39). |
| 0.00 MiB **incremental** swap in the cited native runs | [M1:18–24](../results/m1_gate.md#L18-L24), [M2:17–22](../results/m2_gate.md#L17-L22), [M3:23–33,57](../results/m3_gate.md#L23-L57). Existing swap can be nonzero ([M0 JSON:28556–28558](../results/m0_gate.json#L28556-L28558)). |
| 54/60; BFCL 29/30 (96.7%); HumanEval+ 25/30; median client decode 40.58 tok/s and median TTFT 6.44 s | [Client summary:61](../results/eval60_glimmer15_adaptive_q4kv.jsonl#L61); *derived* `0.9667 × 100` and `6441.4 ms / 1000`, rounded. Separate adaptive/Q4 workload. |
| Validation recall@16 82.39%, decline by draft position; Step-0 parity, `Δτ=0`, no export | [Recall JSON:2–7,18–68](../results/dflash_distill/val_recall16_baseline.json#L2-L68); [pilot JSON:2–10](../results/dflash_distill/colab_pilot_v1/summary.json#L2-L10), [144–154](../results/dflash_distill/colab_pilot_v1/summary.json#L144-L154). L4 platform is the reported pilot context; neither supplied pilot artifact is a billing record. |
| Qwen4-35B-A3B is a sparse alternative for cold bursts | [Qwen project README:3](https://github.com/fiale-plus/qwen4-m3pro-turbo/blob/main/README.md#L3) for the architecture; local final architecture audit:16–19 for the workflow recommendation. No controlled comparison in this release. |

### Do not claim

- **No** universal decode rate, controlled dense-vs-MoE winner, fastest-Mac superlative, full BFCL/HumanEval+ score, or provenance-based guarantee of benchmark decontamination.
- **No** zero total swap, RAM footprint equal to RSS, or zero-copy meaning the GPU reads no weight bytes.
- **No** instantaneous cold starts, portable cache files, operating-system-cold SSD test, or a full 32K session benchmark. Don’t call the TTFT ratios disk restore speedups or apply them to nonmatching prompts.
- **No** all-milestones-passed headline, accuracy-neutral Q4 KV, universal exact greedy equality, or DFlash acceleration with sampling.
- **No** MLX version bit-identical to native dequantization, measured perplexity change for the community export, or 24/24 parity with llama.cpp without its matching token trace. The three MLX shards are 13.78 GiB, not 13.7 GiB rounded to one decimal.
- **No** improved trained drafter, exported adapter or published training-cost number without a billing artifact. Step-0 parity is a correctness milestone only.
