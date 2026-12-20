# Publication checklist

**Operator instructions only.** Review each gate before proceeding. Drafting the pack does not create any remote repositories, push Git commits, upload files, or change the site checkout.

## 1. Prepare and audit locally

From the runtime checkout, build with the [Quick Start](../README.md#quick-start). If a build directory already exists with a different CMake generator, use a fresh directory or rebuild that directory deliberately; don’t remove existing evidence. Run the tests on an Apple Silicon Mac with Metal 4.

```bash
cd ~/repos/fiale-plus/glimmer15-m3pro-turbo
python3 tools/prepublish_audit.py && ctest --test-dir build
```

- Treat both checks as required. The current simple audit can flag a credential substring in a C++ `disk` subtraction assignment with no intervening space in `src/prefix_cache.cpp`. Review the actual text and fix the scanner to use a credential-shaped match in a separate reviewed change if this false positive persists; do **not** disable the audit or release on a failing check.
- Read the [M1](../results/m1_gate.md), [M2](../results/m2_gate.md) and [M3](../results/m3_gate.md) results. `ctest` passing does not convert the M0 YELLOW or M3 NOT PASSED hardware verdicts into passes. Verify the writer guardrails and leave the verdicts visible.
- Review all candidate evidence for machine-local paths, credentials, private prompts, model output and redistribution rights. Do not stage model weights, binary fixtures, trace packs, cache state, raw server logs, access tokens or environment files.
- The current ignore rules exclude some raw JSON the report cites. Preserve untouched raw artifacts in a private location. The optional block below redacts the home prefix in **only the named evidence files**, keeping line numbers and metrics unchanged. Run this only once ready to prepare public evidence; manually inspect the output before staging. If a file can’t be shared, omit it and replace its public links with a shareable excerpt or mark that source local-only.

```bash
python3 - <<'PY'
import json
from pathlib import Path

paths = [Path('results') / name for name in (
    'm0_gate.json', 'm2_gate.json', 'm3_gate.json',
    'track_a_sweep_20261219T082830_198505Z.json',
    'track_a_prompt_token_ids.json',
)]
home = str(Path.home())
escaped_home = home.replace('/', r'\/')
for path in paths:
    original = path.read_text()
    public = original.replace(home, '~').replace(escaped_home, '~')
    assert json.loads(public) == json.loads(original.replace(escaped_home, home).replace(home, '~'))
    if public != original:
        path.write_text(public)
PY
```

After reviewing the files and confirming the raw client task log is publishable, stage the source, docs and selected evidence. Inspect the staged tree, including any previously staged files. Add other artifacts only by explicit review.

```bash
git add .gitignore CMakeLists.txt LICENSE NOTICE README.md docs shaders src tests tools
git add results/m{0,1,2,3}_gate.md results/m1_gate.json \
  results/track_a_sweep_20261219T082830_198505Z.md \
  results/track_a_prefill_20261219T084608_182633Z.md \
  results/track_b_w4a16_vs_w4a8.json \
  results/track_b_parity/conversion_parity_report.json \
  results/eval60_glimmer15_adaptive_q4kv.jsonl \
  results/dflash_distill/val_recall16_baseline.json \
  results/dflash_distill/colab_pilot_v1/summary.json
git add -f results/m0_gate.json results/m2_gate.json results/m3_gate.json \
  results/track_a_sweep_20261219T082830_198505Z.json \
  results/track_a_prompt_token_ids.json
git diff --cached --check
git diff --cached --stat
git status --short
python3 tools/prepublish_audit.py && ctest --test-dir build
```

## 2. Create and publish the GitHub runtime repo — only after sign-off

Check your `gh` account can publish to `fiale-plus`. The command below assumes a new remote and no existing `origin`; inspect `git remote -v` first. If the remote already exists, confirm ownership, URL and history before linking it. Don’t replace another remote or force-push.

```bash
gh auth status
git remote -v
git branch --show-current
```

After confirming `main`, the staged content and all local gates:

```bash
git commit -m "Publish Glimmer 1.5 Metal runtime and benchmark documentation"
gh repo create fiale-plus/glimmer15-m3pro-turbo --public \
  --source=. --remote=origin --description 'Native Metal 4 inference for Muse Glimmer 1.5 on Apple Silicon'
git push -u origin main
```

Confirm the public README renders and all evidence links resolve. Check the Apache 2.0 license and notices are present. GitHub hosts the code and reviewed reports; it does not host model shards or training traces.

## 3. Publish the Hugging Face model files — only after sign-off

Verify that upstream redistribution terms are met and the Meta `LICENSE` and `USAGE_POLICY.md` are included. Authenticate with write access to `fiale-plus` using `hf auth login` if needed. Do not paste credentials into shell arguments or docs. The release repo should contain the converted text model only, not the original target or assistant.

```bash
MODEL_DIR=~/Models/muse-glimmer-1.5-mlx-q4gs128
cmp docs/HF_MODEL_CARD.md "$MODEL_DIR/README.md" && (
  cd "$MODEL_DIR" &&
  shasum -a 256 model-*.safetensors &&
  wc -c model-*.safetensors
)
```

Compare all hashes and byte counts to [the model card](HF_MODEL_CARD.md#files-and-sha-256) and confirm the index lists exactly the three reviewed shards. Stop on any mismatch. When approved, copy only allowlisted files into a clean temporary upload directory rather than uploading the full model working directory:

```bash
(
  set -eu
  model=~/Models/muse-glimmer-1.5-mlx-q4gs128
  hub=fiale-plus/Muse-Glimmer-1.5-30B-Text-QAT-MLX-4bit-gs128
  upload_dir=$(mktemp -d "${TMPDIR:-/tmp}/glimmer15-hf.XXXXXX")
  trap 'rm -rf -- "$upload_dir"' EXIT
  cmp docs/HF_MODEL_CARD.md "$model/README.md"
  cp "$model"/{README.md,LICENSE,USAGE_POLICY.md,config.json,generation_config.json,chat_template.jinja,tokenizer.json,tokenizer_config.json,model.safetensors.index.json,conversion_parity_report.json,model-00001-of-00003.safetensors,model-00002-of-00003.safetensors,model-00003-of-00003.safetensors} "$upload_dir/"
  hf repo create "$hub" --repo-type model --public
  hf upload "$hub" "$upload_dir" . --repo-type model --commit-message 'Publish text-only QAT-preserving MLX conversion'
)
```

On current Hugging Face CLI versions `hf repos create` is the canonical spelling and `hf repo create` may warn or be unavailable. If the model repo already exists, verify it before uploading instead of recreating it. After upload, review the rendered frontmatter and file list. Record the Hub revision and verify the checksum table against the published revision before announcing it.

## 4. Publish the site article — only after sign-off

The Jekyll page belongs at `~/repos/fiale-plus/fiale-plus.github.io/glimmer15-m3pro-turbo.md`, with URL `/lab/glimmer15-m3pro-turbo/`. The writer pack after the marker is editorial material, not part of the site page. Use the site’s Ruby/Bundler environment; if macOS selects its system Ruby, put your installed Homebrew Ruby first with `export PATH="$(brew --prefix ruby)/bin:$PATH"`. From the runtime checkout, extract the article and validate the frontmatter before editing the site’s Lab index:

```bash
python3 - <<'PY'
from pathlib import Path
source = Path('docs/SITE_ARTICLE_DRAFT.md').read_text()
page, marker, _ = source.partition('<!-- WRITER PACK START')
assert marker, 'writer-pack delimiter missing'
assert page.startswith('---\n'), 'frontmatter must start at byte zero'
header = page.split('---\n', 2)[1]
assert 'layout: default\n' in header
assert 'permalink: /lab/glimmer15-m3pro-turbo/\n' in header
assert all(f'{key}: ' in header for key in ('title', 'description'))
dest = Path.home() / 'repos/fiale-plus/fiale-plus.github.io/glimmer15-m3pro-turbo.md'
with dest.open('x') as out:
    out.write(page.rstrip() + '\n')
PY
cd ~/repos/fiale-plus/fiale-plus.github.io
bundle check && bundle exec jekyll build --strict_front_matter --destination /tmp/glimmer15-site-preview
test -s /tmp/glimmer15-site-preview/lab/glimmer15-m3pro-turbo/index.html
git status --short
```

Preview the page locally. Add a link from `lab.md` to the permalink if desired, review the diff, and confirm the GitHub and Hugging Face release links are live before deploying. Only then commit the page (and `lab.md` if changed) and use the site repository’s normal deployment workflow. Give partner writers the guardrail table along with the article, not as public page content.
