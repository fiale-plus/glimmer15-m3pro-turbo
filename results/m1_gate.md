# Track C Milestone 1 hardware gate

Apple M3 Pro, macOS 27.3: **PASS**

| Gate | Measured | Required | Status |
|---|---:|---:|---|
| worst_hidden_cosine | 0.99997068 | ≥ 0.999 | PASS |
| logit_cosine | 0.99999964 | ≥ 0.9995 | PASS |
| wrap_logit_cosine | 0.99999999 | ≥ 0.9995 | PASS |
| ar_tok_s | 9.23582 | ≥ 8.84 | PASS |
| prefill_4k_tok_s | 88.0603 | ≥ 85.0 | PASS |
| top1 | PASS | PASS | PASS |
| greedy_24_exact | 24/24 | PASS | PASS |
| wrap_top1 | PASS | PASS | PASS |
| zero_incremental_swap | PASS | PASS | PASS |

| Run | Prefill tok/s | Decode tok/s | TTFT (s) | RSS (MiB) | Swap Δ (MiB) |
|---|---:|---:|---:|---:|---:|
| golden | 4.95 | 8.28 | 4.44 | 31.00 | 0.00 |
| wrap_whole | 83.02 | 0.00 | 24.72 | 20.61 | 0.00 |
| wrap_split_2047_5 | 83.48 | 0.00 | 24.58 | 20.75 | 0.00 |
| ar_128 | 6.59 | 9.24 | 3.34 | 19.53 | 0.00 |
| prefill_1k | 75.56 | 9.20 | 13.55 | 19.44 | 0.00 |
| prefill_4k | 88.06 | 7.87 | 46.51 | 19.64 | 0.00 |

Wall-clock rates exclude model/PSO initialization but include lazy mmap page-in and Metal submission/wait.
TTFT is measured from the start of prefill. RSS is process RSS; Metal-managed residency is not included in that metric.
Hidden cosine is the minimum over every token and captured layer, including the final norm.
