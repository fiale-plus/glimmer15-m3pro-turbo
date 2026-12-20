# glimmer15-m3pro-turbo

A standalone **C++20 / Objective-C++ / Metal 4** inference runtime for **Meta Muse Glimmer 1.5 (30B dense)**, tuned for persistent coding sessions on Apple Silicon. It directly `mmap`s Meta’s unmodified `fractional_q4 gs=256` QAT text shards 1–3 (**13.38 GiB** on disk; no vision shard) and runs the official `INT4-assistant` for DFlash-2. The native runtime has **zero MLX, PyTorch, or llama.cpp dependencies**. HTTP serving uses a small Python helper for tokenization and chat templates.

## Measured on a 36 GiB M3 Pro

Native hardware gates ran on macOS 27.3. The native AR, speculation, SSD restart and 32K runs below recorded **0.00 MiB incremental swap**. That does not mean the machine had no existing swap or that the results apply under arbitrary memory pressure.

| Workload | Result | Scope |
| --- | ---: | --- |
| Native autoregressive (AR) / 4K prefill | **9.24 / 88.06 tok/s** | Current [M1 rerun](results/m1_gate.md); separate rates |
| DFlash-2 mixed decode, `K=7` | **27.27 tok/s** | **+27.4%** over the local `llama.cpp` Track A arm (21.40 tok/s); same prompt IDs, different weight/KV formats ([M2](results/m2_gate.md)) |
| Coding decode, `K=7` | **31.05 / 30.62 tok/s** | 1K code review / 4K repository-context prompts ([M2](results/m2_gate.md)) |
| Tool-call decode, `K=15` | **47.21 tok/s** | One JSON tool-call prompt; not a suite average ([M2](results/m2_gate.md)) |
| SSD restart reuse, 4K / 16K | **57.1× / 207.3× lower TTFT** | Warmed-engine CLI TTFT (`0.800 / 0.921 s`, excluding engine init & separate warm-up; Q4 KV + 64-token suffix, OS page cache intact); restore itself took **103.7 / 129.7 ms** ([M3](results/m3_gate.md)) |
| Warm decode reaching 32K | **27.78 tok/s** | `q4_qat` arm; final 64 decode steps only ([M3](results/m3_gate.md)) |
| 60-task coding/tool showdown | **54/60**, **40.58 tok/s** median client decode | Adaptive `q4_qat` run, not the daily-driver preset; **29/30 (96.7%)** on the BFCL v3 subset ([summary](results/eval60_glimmer15_adaptive_q4kv.jsonl#L61)) |

## Quick Start

Use an Apple Silicon Mac with Metal 4 (macOS 26+ and Xcode tools with a Metal 4 SDK), CMake 3.20+, Ninja, Python 3 and the Hugging Face CLI. Run the following from the source checkout. If Hugging Face requires authentication or acceptance of upstream terms, do that before downloading.

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --exclude "model-00004-of-00004.safetensors" \
  --local-dir ~/Models/muse-glimmer-1.5-int4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --local-dir ~/Models/muse-glimmer-1.5-int4-assistant

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

python3 -m venv ~/.venvs/glimmer15
~/.venvs/glimmer15/bin/python -m pip install jinja2 tokenizers
mkdir -p -m 700 ~/.cache/glimmer15

build/glimmer15_server --ctx 32768 --kv-mode fp16 \
  --spec-mode dflash --draft-k 7 --prefix-cache-dir ~/.cache/glimmer15 \
  --python ~/.venvs/glimmer15/bin/python
```

The server uses the download paths above by default; override them with `--model DIR` and `--assistant DIR`. It listens on `127.0.0.1:8080`, handles one request at a time, and has no authentication or TLS. Don’t expose it through a public proxy.

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsSN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain stable sorting in two sentences."}],"temperature":0,"reasoning_effort":"low","max_tokens":128,"stream":true}'
```

**Keep the prefix stable.** Keep system instructions, tool schemas, and the repository context token-identical at the start of each request. Leave room inside the context limit for generation. The private SSD cache holds prompt IDs and inference state; use one server per cache directory. Set `"cache_prompt":false` or send `X-Glimmer-Cache: off` to disable reuse and saving for a request.

## Honest Disclosures & Known Limitations

- **FP16 is the recommended default through 16K, and for the 32K daily-driver allocation above.** It is the CLI default, not the bare HTTP server default (`q4_qat`). Try `q4_qat` at 32K+ when decode bandwidth matters; that is advice, not a measured crossover. Global Q4 KV is not transparent: the 4K logit cosine was **0.99726**; the 1K run shared an exact **29/65** greedy prefix with FP16. That is a prefix-length measurement, not an answer-accuracy score. **M3 did not pass overall**, including an adaptive coding regression; prefer fixed `K=7` for coding.
- **Sampling bypasses DFlash-2.** `temperature > 0` uses target AR. The server defaults to high reasoning; explicitly send `reasoning_effort: "low"` when matching the daily-driver preset. M2 matched native AR on **5/6** sweep prompts, not all of them.
- **Dense cold prefill is still the cost.** The roughly 27.8B-class text path does not get sparse MoE compute savings. Native 4K and Track A FP16 4K/16K results put this workload around **88–91 tok/s**, not instant cold starts. Keep [qwen4-m3pro-turbo](https://github.com/fiale-plus/qwen4-m3pro-turbo) alongside it for short, unrelated requests; no controlled head-to-head claim is implied.
- **32K is a bounded test.** It measured the last **64** steps reaching the context limit, not sustained multi-turn generation at or beyond it. Low process RSS excludes Metal-managed residency and is not total RAM use.
- **The Colab L4 pilot verified Step-0 parity only.** Held-out `Δτ=0`; no improved assistant was exported. Selected-subset results are for the recorded 60-task subset, not a full-suite or general capability claim.

## Architecture & Companion Tools

- **Native packed execution:** read-only safetensors mappings, Metal 4 packed projections, GPU argmax, and separate sliding-window and global KV. DFlash-2 stages target KV during verification and commits only the consumed prefix.
- **Local serving:** OpenAI-style chat completions with streaming, tool-call parsing and reasoning separation; exact-token RAM/SSD prefix reuse via `GLPC0001` snapshots. See `/health`, `/v1/models` and `/metrics` on loopback.
- [`tools/convert_qat_to_mlx.py`](tools/convert_qat_to_mlx.py) repacks the original trained codes for MLX without re-quantization; FP16 affine bias rounding still applies. The converted model is not used by the native runtime.
- [`tools/mlx_glimmer_oracle.py`](tools/mlx_glimmer_oracle.py) runs the separate MLX reference and emits golden fixtures. [`tools/dflash_distill/`](tools/dflash_distill/) contains research tooling for clean-room trace capture, replay, and draft adaptation.

[Technical report](docs/TECHNICAL_REPORT.md) · [MLX model card](docs/HF_MODEL_CARD.md) · [Site writer pack](docs/SITE_ARTICLE_DRAFT.md) · [Release checklist](docs/PUBLISH_CHECKLIST.md)

Runtime code: [Apache 2.0](LICENSE); see [NOTICE](NOTICE). Meta’s checkpoints are separate downloads; see the upstream [license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/main/LICENSE) and [Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/main/USAGE_POLICY.md). Per upstream disclosures, Muse Glimmer 1.5 is not intended for users under 18 and, like all language models, can generate inaccurate, biased, or otherwise unsafe outputs; verify generated code and tool actions before execution.
