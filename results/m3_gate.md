# Track C Milestone 3 hardware gate

Apple M3 Pro, macOS 27.3: **NOT PASSED**

| Section | Check | Result |
|---|---|---|
| parity | code_review_1k_logits | PASS |
| parity | code_review_1k_greedy | FAIL |
| parity | code_review_1k_allocation | PASS |
| parity | code_review_1k_no_decode_slowdown | FAIL |
| parity | repo_context_4k_logits | FAIL |
| parity | repo_context_4k_greedy | PASS |
| parity | repo_context_4k_allocation | PASS |
| parity | repo_context_4k_no_decode_slowdown | PASS |
| prefix_small | unaligned_ssd | PASS |
| prefix_small | unaligned_state | PASS |
| prefix_small | unaligned_tokens | PASS |
| prefix_small | longest_exact_prefix | PASS |
| prefix_small | corruption_rejected | PASS |
| prefix4k | restarted_ssd | PASS |
| prefix4k | exact_tokens | PASS |
| prefix4k | byte_exact_state | PASS |
| prefix4k | restore_under_500ms | PASS |
| prefix4k | ttft_speedup | PASS |
| prefix4k | zero_incremental_swap | PASS |
| prefix16k | restarted_ssd | PASS |
| prefix16k | exact_tokens | PASS |
| prefix16k | byte_exact_state | PASS |
| prefix16k | restore_under_500ms | PASS |
| prefix16k | ttft_speedup | PASS |
| prefix16k | zero_incremental_swap | PASS |
| long32k | reached_32k | PASS |
| long32k | warm_decode | PASS |
| long32k | zero_incremental_swap | PASS |
| adaptive | mixed_at_least_27 | FAIL |
| adaptive | matches_fixed_k7 | PASS |
| adaptive | tool_at_least_44 | PASS |
| adaptive | coding_matches_k7 | FAIL |
| adaptive | zero_incremental_swap | PASS |
| http | loopback_only | PASS |
| http | health | PASS |
| http | models | PASS |
| http | metrics | PASS |
| http | ram_restore | PASS |
| http | cache_off | PASS |
| http | tool_schema | PASS |
| http | stream_tool_schema | PASS |
| http | low_warm_turn2 | PASS |
| http | low_content | PASS |
| http | low_reasoning | PASS |
| http | high_warm_turn2 | PASS |
| http | high_content | PASS |
| http | high_reasoning | PASS |

## Measurements

- 32K: prefill 420.46 s, final 64 decode steps 27.78 tok/s, RSS 25.62 MiB, Metal 15973.20 MiB, swap Δ 0.00 MiB.
- HTTP low: Turn 2 first text/reasoning 0.808 s, cached 182 tokens.
- HTTP high: Turn 2 first text/reasoning 0.517 s, cached 293 tokens.
- code_review_1k: cosine **0.99930575**, exact greedy prefix **29/65**, global KV 104.00 → 32.50 MiB, decode 28.09 → 27.13 tok/s.
- repo_context_4k: cosine **0.99725945**, exact greedy prefix **65/65**, global KV 104.00 → 32.50 MiB, decode 19.68 → 23.00 tok/s.
- prefix4k: cold 45.676 s → warm 0.800 s (57.1×); restore 103.7 ms, file 135.04 MiB.
- prefix16k: cold 190.959 s → warm 0.921 s (207.3×); restore 129.7 ms, file 183.83 MiB.
- FP16 K7 / adaptive mixed 26.83 / 26.92 tok/s; adaptive tool 45.08 tok/s. Fixed K7 was reused from the first sweep on this host.

TTFT for CLI runs excludes engine construction and a separate warm-up prompt. SSD restart refers to a new process; OS page cache is not purged. HTTP TTFT measures the first reasoning/content/tool delta, not the role frame.

## Regression runs

- `ctest`: PASS
- `test_m1_golden.py`: PASS
- `test_m2_dflash.py --correctness-only`: PASS
- `bench_frac_q4`: PASS (tensor checks; performance verdict YELLOW, same as the M0 baseline)
