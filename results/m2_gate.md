# Track C Milestone 2 hardware gate

Apple M3 Pro, macOS 27.3: **PASS**

| Gate | Status |
|---|---|
| taps | PASS |
| transactions | PASS |
| greedy_24_exact | PASS |
| first_draft_oracle | PASS |
| mixed_23_tok_s | PASS |
| json_tool_call_40_tok_s | PASS |
| zero_incremental_swap | PASS |

Minimum tap cosine: **0.99997898**.

| Arm | Native mixed tok/s | llama.cpp | Native tool tok/s | llama.cpp | Draft ms | Verify ms | Round ms | Tokens/round | Max swap Δ MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native_ar | 8.79 | 8.24 | 8.56 | 8.14 | 0.00 | 113.83 | 113.83 | 1.00 | 0.00 |
| native_dflash_k7 | 27.27 | 21.40 | 43.73 | 33.29 | 22.06 | 130.99 | 153.05 | 4.17 | 0.00 |
| native_dflash_k15 | 20.70 | 17.89 | 47.21 | 39.96 | 32.76 | 197.17 | 229.93 | 4.76 | 0.00 |
| native_dflash_adaptive | 26.39 | — | 41.97 | — | 22.64 | 136.39 | 159.04 | 4.20 | 0.00 |

| Arm | Mixed τ native / llama.cpp | Tool τ native | Exact native AR prompts |
|---|---:|---:|---:|
| native_ar | 0.00 / — | 0.00 | 6/6 |
| native_dflash_k7 | 3.18 / 3.13 | 5.48 | 5/6 |
| native_dflash_k15 | 3.77 / 3.84 | 9.64 | 5/6 |
| native_dflash_adaptive | 3.24 / — | 5.48 | 5/6 |

| Prompt | AR native / llama.cpp | K7 native / llama.cpp | K15 native / llama.cpp | Adaptive native |
|---|---:|---:|---:|---:|
| python_intervals | 9.02 / 8.27 | 22.07 / 20.04 | 14.93 / 16.73 | 20.04 |
| python_toposort | 8.88 / 8.31 | 23.00 / 16.71 | 17.31 / 13.24 | 22.65 |
| json_tool_call | 8.56 / 8.14 | 43.73 / 33.29 | 47.21 / 39.96 | 41.97 |
| algorithm_reasoning | 8.80 / 8.21 | 26.49 / 21.30 | 18.02 / 16.50 | 26.00 |
| code_review_1k | 8.74 / 8.17 | 31.05 / 23.10 | 25.88 / 19.26 | 30.54 |
| repo_context_4k | 8.63 / 8.09 | 30.62 / 22.48 | 26.02 / 19.67 | 30.91 |

Rates use summed decode tokens / summed wall time (prefill's first prediction excluded), with the same 256-token cap and EOS enabled. Prompt IDs are independently regenerated and checked against the Track A SHA-256 hashes. Track A uses GGUF Q4_K and hybrid target KV; native uses the packed INT4 checkpoints and FP16 target KV. Per-prompt token parity and per-width round timings are in the JSON.
Native AR rows were reused from the first sweep on this host; the selector fix does not affect AR.
