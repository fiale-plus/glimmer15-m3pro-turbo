---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4
tags: [muse_glimmer, mlx, qat, 4-bit, apple-silicon, text-only, fractional_q4]
---

# fiale-plus/Muse-Glimmer-1.5-30B-Text-QAT-MLX-4bit-gs128

A community **text-only MLX conversion** of [Meta Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4). It preserves the original 4-bit QAT codes and represents their trained group boundaries in MLX’s affine layout. No vision tower, DFlash-2 assistant, fine-tuning, or new learned weights are included. This is not a Meta release. The [native Metal runtime](https://github.com/fiale-plus/glimmer15-m3pro-turbo) uses Meta’s original shards, **not** this export.

## Why group size 128?

Meta stores fractional Q4 as `(q + offset) × scale` with `gs=256`. The converter repacks the same nibble codes for MLX and duplicates each scale and affine bias into two 128-weight groups. The affine bias is `FP16(FP32(offset) × FP32(scale))`. This makes the MLX metadata compatible without finding a new quantization grid. **4.25 bits per weight** is the packed affine cost (`4 + 32/128`), not an average including unquantized tensors and file overhead.

The three weight shards total **14.80 GB / 13.78 GiB**. Against the **reported 19.54 GB** size of the `mlx-community` BF16-derived PTQ conversion, that is a **4.74 GB** size difference. The comparison is archival, not a local remeasurement of that download; checkpoint coverage and layout may differ. It does not isolate PTQ overhead or establish a quality difference.

Meta’s [QAT quantization spec](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/main/qat_quantization_spec.json) warns of **+3.1%–3.7% relative perplexity** when its dequantized QAT weights are re-quantized on a smaller grid. This export avoids that re-quantization step. The percentage is Meta’s result for that procedure, **not** a perplexity measurement for this release or for the BF16-derived community conversion.

### Fidelity and compatibility

- **Code-preserving, not bit-identical dequantization.** In the [16-module conversion check](https://github.com/fiale-plus/glimmer15-m3pro-turbo/blob/main/results/track_b_parity/conversion_parity_report.json), the largest measured FP32 comparison RMSE was **`3.998210740974173e-05`** at `lm_head` (~`4.0e-5`); the largest sampled transformer-projection RMSE was **`4.354212251200806e-06`** (layer 1 `mlp.down_proj`); layer 0 `mlp.down_proj` was `4.334050117904553e-06` (~`4.3e-6`). This comparison includes MLX FP16 dequantization and rounding of the folded affine bias. It is not a full-model error bound.
- **MLX 0.32.1 workaround.** In the tested build, `mx.repeat`-expanded metadata could be non-contiguous and silently produce incorrect `mx.dequantize` results. The converter explicitly calls `mx.contiguous` on the repeated scales and biases. This is a converter-side workaround, not a claim that upstream shipped a fix.
- **Greedy fixture:** **24/24 exact token IDs** between MLX W4A16 and W4A8, at **8.84** and **8.53 tok/s**, respectively ([Track B](https://github.com/fiale-plus/glimmer15-m3pro-turbo/blob/main/results/track_b_w4a16_vs_w4a8.json)). The saved [native M1 result](https://github.com/fiale-plus/glimmer15-m3pro-turbo/blob/main/results/m1_gate.md) also matches this fixture **24/24**. These are one-prompt greedy checks, not a suite-wide parity guarantee. Track B does not contain a matching `llama.cpp` token trace; the GGUF benchmark in Track A is a separate comparison. W4A8 is an optional oracle activation mode, not a different set of downloadable weights.

## Files and SHA-256

`model.safetensors.index.json` maps tensors to these three shards. Sizes are exact on-disk bytes; the total matches the index’s `metadata.total_size`.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `model-00001-of-00003.safetensors` | 5,527,706,265 | `5baa20a9852e5fd9c514cbb0720197f2a9860c2d1ecd5743c25d5bda7c1e0525` |
| `model-00002-of-00003.safetensors` | 5,485,912,762 | `33835db3fc521249a93dd833d60bdbdb4f1ba530cc27887997433c711bd93de5` |
| `model-00003-of-00003.safetensors` | 3,786,465,989 | `fbc8e6fa4b28a810aa993bb401f01aded3a8501b39d806409a036b3e26313080` |
| **Total** | **14,800,085,016** | — |

Keep the index, config, tokenizer and chat template beside the weights. From the weight directory, verify the release with `shasum -a 256 model-*.safetensors` and `wc -c model-*.safetensors`.

## Run the reference on Apple Silicon

Download the model once the repository is public, or point `--model` at an already prepared directory. Run the following from the [runtime source checkout](https://github.com/fiale-plus/glimmer15-m3pro-turbo):

```bash
hf download fiale-plus/Muse-Glimmer-1.5-30B-Text-QAT-MLX-4bit-gs128 \
  --local-dir ~/Models/muse-glimmer-1.5-mlx-q4gs128

python3 -m venv ~/.venvs/glimmer15-mlx
source ~/.venvs/glimmer15-mlx/bin/activate
python -m pip install 'mlx==0.32.1' numpy tokenizers
python tools/mlx_glimmer_oracle.py \
  --model ~/Models/muse-glimmer-1.5-mlx-q4gs128 \
  --act-quant w4a16 --prompt 'Stable sorting means' --max-tokens 24
```

`--prompt` is raw text, not a chat-template turn. Use `--tokens` with a comma-separated token sequence to replay an exact prompt. This is a greedy reference implementation, not a claim of stock `mlx_lm` support or native server throughput. Text/code and tool-call evaluation are the intended uses; no image support is provided. Per Meta’s upstream model card and Usage Policy, Muse Glimmer 1.5 is not intended for users under 18 and can produce inaccurate, biased, or otherwise unsafe outputs; always review generated code and tool calls before execution.

## License and use

Apache 2.0; see the bundled `LICENSE`. Retain Meta’s bundled `USAGE_POLICY.md` and review it before use or redistribution ([upstream copy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/main/USAGE_POLICY.md)). Credit Meta for the pretrained checkpoint and fiale+ for the format conversion and reference tools.
