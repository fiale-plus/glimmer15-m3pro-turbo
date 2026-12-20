# Glimmer 1.5 DFlash-2 adaptation

The Mac benchmark does not need to be running this stack. `prompts`, `--help`,
the tests, and launcher plans never start a model
or allocate Colab. `capture` explicitly runs the Mac target; save it for after
the benchmark. The launcher allocates only with `--run`.

## Offline workflow

1. Inspect the clean-room tasks with `python3 tools/dflash_distill/dump_coding_traces.py prompts`.
2. **Once the Mac GPU is idle**, run `dump_coding_traces.py capture --allow-target-run --out-dir traces`
   with PyTorch, NumPy, `tokenizers`, and Jinja2 installed. Build `glimmer15_cli`
   first. Capture uses canonical prefill and greedy single-token decode in one
   `--dump-ar-trace` invocation per sequence. Validation also records native M=8
   `first_draft_ids` at the first anchor without committing speculative tokens.
3. Run `dump_coding_traces.py extract-shared-io --out shared_io.safetensors` on
   the Mac if you don't already have this pack. It copies only the packed target
   embedding and `lm_head` from the shard index, without instantiating the target.
4. Run `dump_coding_traces.py diagnose --shared-io shared_io.safetensors --traces traces/*.npz`.
   This is CPU-only; the production assistant and shared matrices are still large
   and the offline replay may take time. Accuracy and Recall@16 use all legal
   generated anchors. `tau_draft` uses the subset actually visited by an M=8
   greedy verification rollout; it excludes the bonus token and does not count
   a terminal bonus-only position as another speculative round. The default
   gate is 0.85 recall and a 0.05 recall-minus-selector gap (both configurable).

The tasks are authored independently of HumanEval+ and BFCL v3, with separate
train/validation premises. This is a seed diagnostic suite, not a statistically
powered claim about either benchmark. Keep the validation prompts fixed when
adding training data. The launcher and trainer never take a full target checkpoint.

## Native AR trace

`glimmer15_cli --tokens CSV --spec-mode none --max-tokens G --dump-ar-trace DIR`
outputs the generated IDs in CLI JSON and four raw little-endian arrays in `DIR`:
`top_ids.i32` and `top_logits.f32` (`[G,32]`), `tail_mass.f32` (`[G]`), and
`taps.f16` (`[T,5,6656]`). Here `G` in the shapes is the number actually emitted
(up to EOS or the requested limit), and `T` is prompt length plus that count.
Allow room in `--ctx` for the final emitted token, which is fed back to collect
its taps without predicting another token. Prefix-cache reuse is not supported.

## G15T0001

One `.npz` per sequence, no pickle. `magic`, `seq_id`, `split` and
`prompt_len` are scalars; `tokens` is the concatenated prompt and greedy
completion. `taps` has shape `[T,5,6656]` in absolute token order (tap layers
1/13/25/37/49). With int8, multiply by `tap_scale[5,6656]` (FP32, per-channel
max-abs calibration). Otherwise `taps` is FP16. `top_ids` and `top_logits` are
`[G,32]`; `tail_mass[G]` is the target's full-softmax mass outside those IDs.
Teacher row `g` predicts token `tokens[prompt_len + g]`. An anchor at index `A`
sees committed taps strictly before `A`, and produces proposals for `A+1` onward.
`native_first_draft` optionally holds the native M=8 proposals for `A=prompt_len`;
those validation bundles use FP16 taps. Full trace IDs must not be used as input
noise rows; those rows always take the shared mask embedding.

## Bounded pilot

```sh
python3 tools/dflash_distill/launch_colab_glimmer_dflash2.py \
  --shared-io shared_io.safetensors --traces traces/*.npz \
  --max-cu 4 --train-mode selector --plan
```

Only after reviewing the plan and the recall gate, replace `--plan` with `--run`
to allow a session and uploads. Choose `lora_qat` (default, rank 16) or `both`
when needed. The launcher aborts on unverifiable usage and reserves time/CU for
stop and verification. It requires an idle account, tries A100 then L4, and
never copies results into the assistant's original directory. Live billing and
cleanup ultimately depend on Colab reporting and honoring the stop request;
any unverified cleanup is an error, not a successful budget stop.

The trainer fails before optimization if the held-out native M=8 IDs don't
match (or there is no native parity evidence). It evaluates packed weights,
retains the best held-out rollout, and writes `model.safetensors` only for
`Δτ >= 0.15`. The output is native `fractional_q4 gs256` plus unchanged configs:
no adapter or runtime changes needed. Read `summary.json` before trying the
checkpoint. Metal and CUDA reduction order is not bitwise interchangeable;
the native parity check is intentional and should not be bypassed.

## CPU oracle

From the repo root:

```sh
uv run --with torch --with numpy --with safetensors \
  python3 -m unittest discover -s tests -p 'test_glimmer_dflash2_distill.py' -v
```

The suite allocates only synthetic tensors. Total process RSS includes the
platform's PyTorch/NumPy runtime and can exceed 200 MB even before tests run.
