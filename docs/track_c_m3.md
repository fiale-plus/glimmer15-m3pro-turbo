# Track C M3: QAT global KV, prefix reuse, and local API

```sh
cmake --build build -j
ctest --test-dir build --output-on-failure
build/glimmer15_server --host 127.0.0.1 --port 8080 --ctx 32768 \
  --kv-mode q4_qat --spec-mode dflash --draft-k adaptive \
  --prefix-cache-dir "$HOME/.cache/glimmer15"
curl http://127.0.0.1:8080/health
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"reasoning_effort":"low","stream":true,"stream_options":{"include_usage":true}}'
```

The server is single-engine and accepts one request at a time. It binds only to IPv4 loopback; there is no remote listener, TLS, or authentication. It runs one persistent Python tokenizer/helper process. The repository helper's shebang targets Pavel's local `mlx-lm` environment. To use another environment, pass `--python /path/to/python` with `tokenizers` and `jinja2` installed. The CLI keeps FP16 as its legacy default; the server defaults to `q4_qat` and DFlash. Sampling requests bypass greedy DFlash and use target AR with temperature, `top_k` and `top_p`.

## Cache layout and consistency

Each global layer stores 16 groups per token (8 K, 8 V); each group uses 16 packed bytes and **two** FP16 parameters (one scale, one fractional offset). This is 320 B per token per layer, versus 1,024 B in FP16 (3.2× smaller). The 13 global layers together use 130 MiB at 32K and 520 MiB at 128K. Quantization runs on GPU on the normalized K and projected V, including current speculative rows. Decode dequantizes into FP32 registers; batched prefill and verification share the native Q4 reader and feed dequantized values into their existing FP16 MMA panels. SWA target and assistant rings remain FP16 and BF16 respectively. Verification never commits a rejected Q4 row.

`GLPC0001` snapshots contain the exact committed IDs, absolute position, payload extent, optional next-token anchor and logits, and a flushed-taps marker. The payload stores valid global rows and valid physical ring slots. The live comparison is exact on token IDs; it never rewinds an SWA ring. A new request can reuse the complete live state, or restore the longest exact RAM/SSD checkpoint, then feed only the suffix. Saved prefill checkpoints use absolute 32-token tiling and stable projections across an interrupted tile, including when a checkpoint falls inside a tile. The FP16 CLI enables this for persistent cache requests; use `--canonical-prefill` for a matching uncached FP16 reference. QAT CLI and both server modes always use stable prefill tiling. Mixed decode/prefill history can be reused live but is not published as a cold-prefill checkpoint: speculative and prefill kernels need not generate identical cache bytes from the same IDs.

In-memory checkpoints are LRU (default 256 MiB); SSD is opt-in and independently LRU (default 4 GiB). Default minimum is 256 tokens. Files include a SHA-256 integrity checksum and a fingerprint of the KV mode, engine layout version, shader sources, checkpoint JSON and local weight-file identity/size/change times. SSD checkpoints are local to those checkpoint files, not a portable interchange format. Files are written through mode-0600 temporary files and atomically renamed. Use a private cache directory, since it stores raw prompt IDs and cache tensors; use one writer process per directory for quota accounting. `cache_prompt:false` or `X-Glimmer-Cache: off` disables both reuse and saving for a request. `/metrics` exposes cache counters, reused length, restore milliseconds and latest-request decode statistics.

Adaptive starts at M=8 and samples M=16 only after sustained high M=8 acceptance (τ ≥ 4.2 or S₆ ≥ 0.40). A two-round trial estimates wall-rate; promotion requires a 3% win, and a falling M=16 EWMA below the M=8 rate triggers fallback. Fixed widths remain available for repeatable comparisons.

## Verification

```sh
python3 tests/test_m3_milestone.py
# Re-run only a section while keeping other measured rows:
python3 tests/test_m3_milestone.py --resume --only http
python3 tests/test_m1_golden.py
python3 tests/test_m2_dflash.py --correctness-only
build/bench_frac_q4 --model "$HOME/Models/muse-glimmer-1.5-int4" --out /tmp/frac_q4_regression.json
```

See `results/m3_gate.md` and `results/m3_gate.json` for measured pass/fail results. The 32K arm leaves 64 slots for decode, reaching the full context on the final step. SSD restart tests start a separate executable and validate the post-continuation state digest as well as output tokens; they deliberately do not drop the OS's file cache. The test stops at the requested token budget rather than silently extending it for comparisons, and reports stricter exact-prefix parity separately from logit cosine.
