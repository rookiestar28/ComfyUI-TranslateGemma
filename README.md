# ComfyUI-TranslateGemma

A ComfyUI integration for TranslateGemma — Google's open source translation model family built on Gemma 3. It supports 55 languages, multimodal image-to-text translation, and 4B / 12B / 27B model variants for different hardware budgets.

<p align="center">
  <img src="assets/TranslateGemma.png" alt="TranslateGemma" />
</p>

[TranslateGemma: A new suite of open translation models](https://blog.google/innovation-and-ai/technology/developers-tools/translategemma/)

---

<details><summary><h2>Latest Updates - Click to expand</h2></summary>

<details>

<summary><strong>More complete translations for images and long text</strong></summary>

- Image batches are translated frame by frame, with one result per frame.
- `auto-continue` translates the paragraphs the model left out, instead of repeating text or adding its own instruction to the output.
- `segmented` keeps the original text of a paragraph that fails, so error messages no longer end up in the translation.
- `prompt_mode=plain`, also used as the last retry in `auto` mode, now opens a proper model turn. It often returned nothing before.
- Auto Detect separates languages that share a script more reliably, such as Russian and Ukrainian, or Arabic and Persian.
- Added an optional extract-only instruction for reading text from images (off by default).

</details>

<details>

<summary><strong>Working Cancel, faster startup, and clearer errors</strong></summary>

- Cancel in ComfyUI now stops a running translation right away.
- Faster startup on current ComfyUI versions: Transformers is imported on the first model load, not at startup.
- A failed model download now shows the likely cause and what to do, such as missing access, a network problem, or a full disk.
- Model load errors show the model and device settings again, without exposing raw exception text.

</details>

<details>

<summary><strong>Current host and dependency versions verified</strong></summary>

- Checked Node Help, labels, and workflow restore in Classic and Vue Nodes with ComfyUI Frontend 1.62.
- Verified Transformers 5.27 on Python 3.12 to 3.14, and the BitsAndBytes 0.51 package alongside 0.49.2.
- Checked text, image, and quantized translation with the real 4B model, and basic translation with 12B.

</details>

<details>

<summary><strong>Python 3.14 and current ComfyUI hosts supported</strong></summary>

- Added Python 3.14 support. The supported range is now Python 3.12 to 3.14.
- Verified the current Transformers 5.x releases alongside the 4.57 line.
- Refreshed the Classic and Vue Nodes checks for current ComfyUI and ComfyUI Frontend releases, including numeric widget editing in Vue Nodes.
- Verified that every example workflow restores the same values from positional and named widget data.

</details>

<details>

<summary><strong>Translation retries and widget labels made safer</strong></summary>

- Retries after an empty model output keep the selected long-text strategy and every other request setting.
- Text and image translation now share one generation path, so both follow the same token budgets and safeguards.
- Repairing raw widget labels no longer replaces a widget's other options, and labels already set by the frontend are left untouched.
- Hugging Face messages now name the supported `HUGGING_FACE_HUB_TOKEN` variable, and warn when the unsupported `HUGGINGFACE_HUB_ENDPOINT` is set instead of `HF_ENDPOINT`.
- Reorganized the model loader and translation node into smaller modules, with behavior tests guarding the existing results.

</details>

<details>

<summary><strong>Shared ComfyUI model roots supported</strong></summary>

- Honors every path registered by ComfyUI for the exact `LLM` category, in host order.
- Reuses the first complete snapshot of the requested model without copying it into the local instance.
- Uses only the first registered/default `LLM` root for automatic download or resume when no complete snapshot exists.

</details>

<details>

<summary><strong>Host compatibility and runtime safety improved</strong></summary>

- Hardened remote-code and unsafe-weight opt-ins so ordinary load failures cannot silently widen trust.
- Improved ComfyUI device-helper compatibility and serialized shared model load/inference/unload ownership.
- Verified Python 3.12 and 3.13 across Transformers 4.57 and 5.x compatibility lanes.

</details>

<details>

<summary><strong>Classic, Vue Nodes, and workflow behavior aligned</strong></summary>

- Added host-backed Classic and Vue Nodes checks for native ComfyUI Node Help, labels, and frontend safety.
- Restored all established controls to default visibility after the advanced-input presentation made parameters appear missing in Classic Nodes.
- Preserved legacy positional workflow values and added named-value compatibility for newer frontend save/restore paths.

</details>

<details>

<summary><strong>Packaging and optional quantization guidance refreshed</strong></summary>

- Synchronized runtime/package version metadata and added verified Python version bounds.
- Added reproducible package-content checks so runtime assets ship without internal development records.
- Updated BitsAndBytes guidance to use the official optional install path while keeping the base install independent.

</details>

</details>

---

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Hugging Face Access (Gated Models)](#hugging-face-access-gated-models)
- [Download Troubleshooting (Hugging Face)](#download-troubleshooting-hugging-face)
- [Model Storage Location](#model-storage-location)
  - [Manual / Offline Download (Recommended for Restricted Networks)](#manual--offline-download-recommended-for-restricted-networks)
- [Node: TranslateGemma](#node-translategemma)
  - [Input Visibility](#input-visibility)
  - [Inputs](#inputs)
  - [Outputs](#outputs)
- [Example Workflows](#example-workflows)
- [Usage Notes](#usage-notes)
  - [Text: Auto Detect](#text-auto-detect)
  - [Image Translation Requires Source Language](#image-translation-requires-source-language)
  - [Image Preprocessing (896×896)](#image-preprocessing-896896)
  - [Notes on Chinese Variants](#notes-on-chinese-variants)
  - [Chinese Conversion-Only Mode](#chinese-conversion-only-mode)
  - [Long Text Strategy](#long-text-strategy)
  - [Language Code Normalization](#language-code-normalization)
- [Default Settings](#default-settings)
- [Advanced Environment Variables](#advanced-environment-variables)
- [Performance Tips](#performance-tips)
- [VRAM Notes (Native Models)](#vram-notes-native-models)
- [Quantization (bitsandbytes)](#quantization-bitsandbytes)
- [Security / Reproducibility Notes](#security--reproducibility-notes)
- [License](#license)

## Features

- Text translation across 55 languages
- Model size selection: 4B / 12B / 27B
- First-run auto download via Hugging Face (requires accepting Gemma terms)
- Flexible inputs: built-in text box + external string input
- Optional image input: translate text found in images (multimodal), including image batches
- Host-aligned device override: `default`, `cpu`, or `gpu:N` when available
- Optional BitsAndBytes quantization as a separate install path
- Chinese conversion-only mode: Simplified↔Traditional conversion via OpenCC without loading the model
- Native Node Help in both Classic and Vue Nodes: right-click the node and choose **Node Info**, or use **Learn More** in the legacy Node Library design
- All established controls visible by default in Classic and Vue Nodes
- Importable workflow templates with legacy positional and newer named-value compatibility

## Installation

Supported runtime:

- Python `>=3.12,<3.15` (Python 3.12, 3.13, or 3.14)
- Transformers `>=4.57.0`
- The PyTorch build supplied and managed by the active ComfyUI installation

### Option A: ComfyUI-Manager

1) Open ComfyUI-Manager.
2) Search for `TranslateGemma`.
3) Install and restart ComfyUI.

### Option B: Manual

1) Clone into your ComfyUI `custom_nodes` directory (from your ComfyUI root):

```bash
cd custom_nodes
git clone https://github.com/rookiestar28/ComfyUI-TranslateGemma.git
```

2) Install dependencies:

```bash
cd ComfyUI-TranslateGemma
pip install -r requirements.txt
```

3) Optional, only for `quantization=bnb-8bit` / `quantization=bnb-4bit` on this project's CUDA path:

```bash
pip install -r requirements-quantization.txt
```

ComfyUI Desktop, Comfy-Desktop, and portable ComfyUI users must run this with the Python environment used by ComfyUI, not a separate global Python. This installs `bitsandbytes>=0.49.2` and does not replace ComfyUI's PyTorch build. If the optional install or backend check fails, keep `quantization=none`.

4) Restart ComfyUI.

## Hugging Face Access (Gated Models)

TranslateGemma repos are gated under the Gemma terms.

1) Visit the model page and accept the license terms:

- `google/translategemma-4b-it`
- `google/translategemma-12b-it`
- `google/translategemma-27b-it`

2) Authenticate (recommended):

```bash
hf auth login
```

Alternatively, set one of these environment variables for the ComfyUI process:

- `HF_TOKEN` (preferred)
- `HUGGING_FACE_HUB_TOKEN` (legacy name, still read by `huggingface_hub`)

3) Restart ComfyUI after changing authentication.

## Download Troubleshooting (Hugging Face)

If the model download stalls at `Fetching ...` or fails with connection errors, it is usually not a node bug.
Common causes: unstable network, corporate firewall/proxy, DNS issues, or regions where `huggingface.co` is blocked
(some China networks).

Things to try:

- Retry: downloads are resumable; restarting ComfyUI often continues where it left off.
- Proxy: set `HTTP_PROXY` / `HTTPS_PROXY` for the ComfyUI process.
- Mirror endpoint (community): set `HF_ENDPOINT` to a mirror URL, then restart ComfyUI.
- Download attempts: `TRANSLATEGEMMA_DOWNLOAD_RETRIES` sets the total number of resumable download attempts per run (default `2`, minimum `1`).
- Offline/manual: download the model on a machine that can reach Hugging Face, then copy the downloaded folder into the
  model cache directory (see **Model Storage Location** below) and restart ComfyUI.

Notes:

- Community mirrors are not official; availability and correctness are not guaranteed.
- When a download fails, the node's error names the likely cause (access, network, or disk) and what to try next.
- If you see `401/403/gated/forbidden`, you likely need to accept the license and/or set `HF_TOKEN`.

## Model Storage Location

Models use a per-repo folder under a ComfyUI `LLM` model root:

- Preferred: `ComfyUI/models/LLM/TranslateGemma/<repo_name>/`
- Fallback (legacy): `ComfyUI/models/translate_gemma/<repo_name>/`
- Registered/shared root: `<registered LLM root>/TranslateGemma/<repo_name>/`

- `ComfyUI/models/LLM/TranslateGemma/translategemma-4b-it/`
- `ComfyUI/models/LLM/TranslateGemma/translategemma-12b-it/`
- `ComfyUI/models/LLM/TranslateGemma/translategemma-27b-it/`

The node checks every path registered by ComfyUI for the exact `LLM` category in host order, then
the built-in instance path and the legacy path. It reuses the first complete snapshot of the exact
requested model. A model of another size or a partial snapshot does not stop the search, and files
from different roots are never combined into one snapshot.

If no complete snapshot exists, automatic download/resume uses the first registered `LLM` root. If
the host has no registered `LLM` category, the existing preferred/legacy destination rule shown
above applies. Mark the intended writable root as `is_default` in ComfyUI's extra model path
configuration so the host places it first, for example:

```yaml
shared_models:
  base_path: ../shared-models
  is_default: true
  LLM: LLM
```

Relative `base_path` values are resolved from the extra-model-path YAML file, so this example uses
`../shared-models/LLM/TranslateGemma/<repo_name>/`. An absolute path is also supported by ComfyUI.
Category names are case-sensitive; use `LLM`. Restart ComfyUI after changing its path configuration.
If the first registered root is read-only, complete snapshots there can still be reused, but a
missing/incomplete model cannot be downloaded or resumed there. The node will not silently write
to another disk; choose a writable default root instead.

Comfy-Desktop, the successor to ComfyUI Desktop, writes this configuration for its shared model
folders at each launch and marks the primary shared folder as the default. It registers the `LLM`
category only when an `LLM` folder exists in a shared folder; it creates that folder at launch when
the instance's own `models` directory already has one. Until then, downloads go to the instance's
`models/LLM`. To download into the shared folder from the start, create `LLM` in the primary shared
models folder and restart Comfy-Desktop. Complete snapshots already in the instance path are still
reused.

### Manual / Offline Download (Recommended for Restricted Networks)

Yes — you can manually download the model files and place them into the folders above.
This is useful if auto-download is slow/unreliable due to network restrictions (e.g. firewall/proxy, unstable DNS, or
regions where `huggingface.co` is blocked).

**What to do:**

1) On a machine that can access Hugging Face, download the **entire** model repo snapshot (all files). Keep each snapshot together under one model root; the node does not combine files across roots.
2) Copy the downloaded folder into your instance or registered/shared `LLM` path, for example:

```
ComfyUI/
  models/
    LLM/
      TranslateGemma/
        translategemma-4b-it/
          config.json
          generation_config.json
          model.safetensors.index.json
          *.safetensors
          pytorch_model*.bin (only with the explicit unsafe-weight opt-in)
          tokenizer_config.json
          special_tokens_map.json
          processor_config.json
          preprocessor_config.json
          chat_template.jinja (if present)
          ... (other files from the repo)
```

3) Restart ComfyUI. The node will load from disk and skip downloading if the snapshot is complete.

Notes:
- Gated models still require accepting the Gemma/TranslateGemma terms on Hugging Face (do this on the download machine).
- An incomplete snapshot is not reused. Automatic recovery targets the first registered/default root; it resumes that folder only when the incomplete copy is already at that destination.
- Pickle-backed `.bin` weights remain blocked unless `TRANSLATEGEMMA_ALLOW_UNSAFE_WEIGHTS=1` is explicitly set for a reviewed, pinned source. Prefer safetensors.

## Node: TranslateGemma

Category: `text/translation`

### Input Visibility

All established controls are visible when the node is created in Classic or Vue Nodes. The `image` and `external_text` link sockets remain available, and existing positional and named workflow values continue to load without migration.

### Inputs

| Name | Type | Description |
|------|------|-------------|
| `text` | STRING | Built-in text input (multiline). Ignored when `external_text` is connected. Empty/whitespace returns empty output. |
| `external_text` | STRING | When connected, **overrides** `text` (even if empty). Intended for chaining from other nodes. |
| `image` | IMAGE | If connected, uses multimodal path to translate text from the image. Requires explicit `source_language` (Auto Detect is not supported for images). A batch is translated frame by frame. |
| `image_enhance` | BOOLEAN | Mild contrast/sharpening to help small text visibility; may introduce artifacts (default: `false`). |
| `image_resize_mode` | COMBO | `letterbox` (preserve aspect ratio, recommended) / `processor` (official resize, may stretch) / `stretch` (force 896×896, may distort). Default: `letterbox`. |
| `image_two_pass` | BOOLEAN | Extract text from image first, then translate extracted text (more accurate, slower). Default: `true`. |
| `target_language` | COMBO | Translation target language. Does not affect `chinese_conversion_only=true`. |
| `source_language` | COMBO | Auto Detect is supported for text only. Images require explicit source language. Default: Auto Detect. |
| `model_size` | COMBO | 4B (fastest) / 12B / 27B trade-off (speed vs quality vs VRAM). Gated repos require HF authentication. See VRAM Notes below for rough estimates. |
| `device` | COMBO | Device override. `default` uses ComfyUI's active device; `cpu` forces CPU; `gpu:N` selects the Nth host GPU option when available. On Windows, ComfyUI exposes only the first GPU unless started with `--cuda-device all`. Invalid saved values fall back to `default`. |
| `prompt_mode` | COMBO | `auto` (structured first, fallback to plain) / `structured` (fail if unavailable) / `plain` (the translation instruction in one Gemma user turn, without the official template). Default: `auto`. |
| `max_new_tokens` | INT | Maximum output tokens. `0` = Auto (based on input length and remaining context budget). Also clamped by the model context window. Default: 512. |
| `max_input_tokens` | INT | Input truncation limit. `0` = Auto (reserve room for output within context). Too low can break multimodal inputs/templates. Default: 2048. |
| `truncate_input` | BOOLEAN | Truncate input if it exceeds `max_input_tokens`. Disable may cause OOM. Default: `true`. |
| `strict_context_limit` | BOOLEAN | Clamp output so input+output stays within model context window. Default: `true`. |
| `keep_model_loaded` | BOOLEAN | Keep model in memory for faster repeated use; may keep VRAM allocated. Default: `true`. |
| `debug` | BOOLEAN | Enable debug logging. Sensitive data is redacted by default. `TRANSLATEGEMMA_VERBOSE_DEBUG=1` enables local troubleshooting details that may include text or full paths. Default: `false`. |
| `chinese_conversion_only` | BOOLEAN | OpenCC conversion only (Simplified↔Traditional) without loading the model. Text-only; image not supported. Default: `false`. |
| `chinese_conversion_direction` | COMBO | `auto_flip` (detect and flip variant) / `to_traditional` (force s→t) / `to_simplified` (force t→s). Default: `auto_flip`. |
| `long_text_strategy` | COMBO | `disable` (default single-call) / `auto-continue` (translate the paragraphs still missing if the model stops early) / `segmented` (paragraph-by-paragraph). Default: `disable`. |
| `quantization` | COMBO | Best-effort VRAM reduction via bitsandbytes. `none` (default) / `bnb-8bit` (up to ~50% less VRAM) / `bnb-4bit` (up to ~75% less VRAM). `none` does not require bitsandbytes; BnB modes require CUDA + optional bitsandbytes install. |

### Outputs

| Name | Type | Description |
|------|------|-------------|
| `translated_text` | STRING | Translated text; one string per frame for an image batch |

## Example Workflows

ComfyUI can expose the JSON files in [`example_workflows/`](example_workflows/) through its workflow template browser, or you can import them manually:

- [`basic_text_translation.json`](example_workflows/basic_text_translation.json): simple text translation.
- [`external_text_override_template.json`](example_workflows/external_text_override_template.json): template for connecting an upstream `STRING` to `external_text`.
- [`chinese_conversion_only.json`](example_workflows/chinese_conversion_only.json): OpenCC Simplified/Traditional conversion without model loading.
- [`image_translation_explicit_source.json`](example_workflows/image_translation_explicit_source.json): image translation template; connect an `IMAGE` input and keep `source_language` explicit.
- [`long_text_segmented.json`](example_workflows/long_text_segmented.json): paragraph-by-paragraph long text translation.

The shipped templates store equivalent positional and named widget values. They restore the same values with either mode and require no workflow migration.

## Usage Notes

### Text: Auto Detect

TranslateGemma's official chat template requires an explicit `source_lang_code`.
When `source_language=Auto Detect`, this node performs a best-effort local detection for text inputs.
If you see wrong-language behavior, pick the `source_language` explicitly.

For scripts used by several languages, it also tells Russian, Ukrainian, Bulgarian and Serbian apart, and Arabic, Persian and Urdu. Very short text can still be ambiguous.

Hindi, Marathi and Nepali share the Devanagari script. Auto Detect recognizes Marathi and Nepali only by their common words and word endings; other Devanagari text, such as many headlines and labels, is read as Hindi. For Marathi or Nepali input it is best to select `source_language` explicitly.

### Image Translation Requires Source Language

For images, `source_language=Auto Detect` is not supported (no OCR pre-pass). Select the correct `source_language`.

An image without text does not give an empty result: the model usually describes the image or says that it contains no text.

### Image Batches

An `IMAGE` batch is translated frame by frame, and the node returns one string per frame in frame order. Each frame is a full model run, so a long video batch takes a long time: select the frames you need before this node. With `keep_model_loaded` off the model is loaded again for every frame, so leave it on for batches.

### Image Preprocessing (896×896)

For image translation, the node supports multiple preprocessing modes via `image_resize_mode`:

- `letterbox` (default): preserve aspect ratio (no stretching) by padding, then resize
- `processor`: rely on the official Gemma3 image processor resize to **896×896** (may stretch)
- `stretch`: force resize to **896×896** (may distort)

If small text is missed, try enabling `image_enhance=true` to apply mild pixel-only enhancement.

`TRANSLATEGEMMA_IMAGE_EXTRACT_INSTRUCTION=1` adds an extract-only instruction to image passes whose target language is the source language (the first pass of two-pass translation, and same-language requests). It is off by default; `0` also turns it off.

**Enhancement tuning (experimental)**:

- `TRANSLATEGEMMA_IMAGE_ENHANCE_MODE`: `gentle` (default) or `legacy`
- `TRANSLATEGEMMA_IMAGE_ENHANCE_CONTRAST`: contrast factor (default `1.10`)
- `TRANSLATEGEMMA_IMAGE_ENHANCE_SHARPNESS`: sharpness factor (default `1.10`)

When `debug=true`, the node prints a redacted filename for the preprocessed temporary PNG and keeps it for inspection. Set `TRANSLATEGEMMA_VERBOSE_DEBUG=1` only when an exact path is required for local troubleshooting.

Additionally, when `debug=true`, the node saves intermediate images in a `debug/` folder inside this custom node's directory:
- `resize_mode` + `enhance_mode` prefixed files
- both the resize-only and enhance-applied variants (when enabled)

These copies of your input images are not deleted automatically; remove them when you no longer need them.

Note: For image translation, `max_input_tokens` values that are too small can truncate the model’s visual tokens and cause unrelated outputs. When truncation is enabled, the node raises the image input budget to at least 2048 tokens.

### Notes on Chinese Variants

For better Traditional Chinese output consistency, the node maps:

- Chinese (Simplified) -> `zh`
- Chinese (Traditional) -> `zh_Hant` (the official chat template reads it as `zh-Hant`)

When `source_language=Auto Detect`, the node will try to distinguish Simplified vs Traditional Chinese:

- Region hints (when available): `zh_TW/zh_HK/zh_MO` -> `zh_Hant`, `zh_CN/zh_SG/zh_MY` -> `zh`
- Character-variant heuristic: counts common simplified/traditional characters and picks `zh_Hant` only when the signal is strong

If the text is too short or ambiguous, Auto Detect may still resolve to `zh`. For guaranteed behavior, select the desired `source_language` explicitly.

Tip: If your input is Simplified Chinese but you want Traditional output, set `source_language=Auto Detect` (or `Chinese (Simplified)`) and `target_language=Chinese (Traditional)`.

When targeting Traditional Chinese, the node applies a best-effort OpenCC post-edit to avoid mixed Simplified/Traditional output:

- Default behavior: when `target_language=Chinese (Traditional)` the node converts Simplified → Traditional (text and image translation)
- OpenCC (`opencc-python-reimplemented`) is part of the base `requirements.txt`; if it is missing, the node returns the unconverted model output (with a note in the console when `debug=true`)
- Disable: set `TRANSLATEGEMMA_TRADITIONAL_POSTEDIT=0` (or `false`)

### Chinese Conversion-Only Mode

For workflows that only need **script conversion** (Simplified ↔ Traditional) without translation, enable `chinese_conversion_only=true`. This mode:

- Uses OpenCC for fast, deterministic conversion
- **Does not load any translation model** (no GPU/VRAM required)
- Returns converted text immediately with minimal latency
- Does **not** require `target_language` to be a Chinese variant (direction is controlled separately)

**Direction selector** (`chinese_conversion_direction`):

- `auto_flip` (default): Auto-detect input variant and convert to the **opposite** script
  - Input Simplified → output Traditional
  - Input Traditional → output Simplified
  - Returns an error if input is ambiguous (ask user to force direction)
- `to_traditional`: Force Simplified → Traditional (`s2t`)
- `to_simplified`: Force Traditional → Simplified (`t2s`)

**Requirements:**

- OpenCC (`opencc-python-reimplemented`), installed with the base `requirements.txt`

**Limitations:**

- Text-only: if `image` is connected, returns an error (use normal translation mode for images)
- No cross-language translation (e.g., English → Chinese still requires the model)
- `auto_flip` may fail on short/ambiguous inputs; use forced direction in those cases

**When to use:**

- You have Chinese text and only need to change the script variant
- You want to avoid model download/load overhead
- You need deterministic, reproducible output (no LLM randomness)

### Long Text Strategy

For long texts, the model may stop early (emitting `<end_of_turn>`) before completing the translation. The `long_text_strategy` option provides two approaches:

**`disable`** (default): Standard single-call behavior. Suitable for most inputs.

**`auto-continue`** (also accepts `auto_continue`): Best-effort translation of paragraphs the model left out of a long input.

- Only triggers when: input is long (≥512 tokens), model stopped via `<end_of_turn>`, and input was not truncated.
- Translates the source paragraphs that are still missing, as normal text, in up to 2 additional rounds.
- Acts only on whole missing paragraphs: the source needs blank lines between paragraphs, and each non-empty line of the output counts as one finished paragraph. A paragraph that stopped in its middle stays incomplete, and output wrapped onto extra lines can hide an early stop.
- Uses overlap trimming to avoid duplicated text at continuation boundaries.
- Trade-off: up to 3× model calls when paragraphs are missing; none when the output is complete.

**`segmented`**: Translate paragraph-by-paragraph.

- Splits input by blank lines (preserves original separators).
- Translates each paragraph in a separate model call.
- Reassembles with original blank lines preserved.
- If single paragraphs fail, they keep their original text and the console shows a warning with the count. If every paragraph fails, the node reports the error.
- Trade-off: slower (N model calls for N paragraphs), but handles very long documents and preserves paragraph structure.

**When to use:**

| Scenario                                 | Recommended     |
|------------------------------------------|-----------------|
| Short/medium text (<2000 chars)          | `disable`       |
| Long text that sometimes truncates early | `auto-continue` |
| Very long document with many paragraphs  | `segmented`     |
| Speed is critical                        | `disable`       |

**Recommended settings for long documents:**

- Set `max_input_tokens=0` and `max_new_tokens=0` (Auto) so the node stays context-aware.
- If you see early stops with incomplete output: try `long_text_strategy=auto-continue`.
- For very long documents or many paragraphs: try `long_text_strategy=segmented` (more robust, but slower).

**Limitations:**

- Text-only: the image path does not use these strategies.
- `segmented` mode has higher latency for many-paragraph documents.
- `auto-continue` does not continue a source without blank lines. If the model skipped a paragraph in the middle, the added text may repeat a later one.

### Language Code Normalization

The language inputs normally carry language names from the dropdown. If a workflow supplies a language code instead, both `_` and `-` variants are accepted (e.g., `zh_Hant` and `zh-Hant`). The node passes its internal codes (such as `zh_Hant`) to the official TranslateGemma chat template, which converts `_` to `-` itself.

If an unsupported language is passed, the node prints a warning and defaults to English. Set `TRANSLATEGEMMA_STRICT_LANG=1` to raise an error instead.

## Default Settings

The following are the authoritative defaults for configurable widgets (link inputs are excluded):

| Setting | Default | Notes |
|---------|---------|-------|
| `target_language` | `English` | Translation target |
| `source_language` | `Auto Detect` | Text only; images require an explicit source language |
| `model_size` | `4B` | Smallest, fastest |
| `device` | `default` | Use ComfyUI's active device |
| `prompt_mode` | `auto` | Structured first, then plain fallback |
| `max_new_tokens` | `512` | Use `0` for auto-sizing |
| `max_input_tokens` | `2048` | Input truncation limit (`0` = Auto) |
| `keep_model_loaded` | `true` | Avoids reload overhead |
| `truncate_input` | `true` | Prevents OOM on long texts |
| `strict_context_limit` | `true` | Clamp output to the model context window |
| `debug` | `false` | Enable for diagnostics |
| `image_resize_mode` | `letterbox` | Preserves aspect ratio |
| `image_enhance` | `false` | Enables contrast/sharpening |
| `image_two_pass` | `true` | Extract then translate |
| `chinese_conversion_only` | `false` | OpenCC conversion without model |
| `chinese_conversion_direction` | `auto_flip` | Auto-detect and flip variant |
| `long_text_strategy` | `disable` | Single-call (no continuation) |
| `quantization` | `none` | No quantization (full precision) |

## Advanced Environment Variables

Set these for the ComfyUI process and restart ComfyUI. Numeric values outside the listed range are clamped; invalid values fall back to the default.

| Variable | Default | Range | Effect |
|----------|---------|-------|--------|
| `TRANSLATEGEMMA_AUTO_MAX_NEW_TOKENS_MAX` | unset | 64–8192 | Optional hard cap for `max_new_tokens=0` (Auto). If unset, Auto is limited by the remaining context budget and the safeguards below. |
| `TRANSLATEGEMMA_GENERATION_HEURISTIC_MULTIPLIER` | `2.0` | 1.0–10.0 | Output cap per model call: `input_tokens × multiplier + headroom`. This cap also applies when `max_new_tokens` is set explicitly; raise it for unusually long outputs. |
| `TRANSLATEGEMMA_GENERATION_HEADROOM` | `64` | 0–1024 | Extra tokens added to the output cap above. |
| `TRANSLATEGEMMA_REPEAT_GUARD_WINDOW` | `12` | 4–64 | Stops generation when this many identical tokens repeat in a row. |
| `TRANSLATEGEMMA_REPEAT_GUARD_MIN_GEN` | `32` | 8–256 | Minimum generated tokens before the repeat guard can stop generation. |

Other variables are documented in their sections: download attempts, image enhancement, image text extraction, Traditional Chinese post-edit, strict language codes, BitsAndBytes, remote code, unsafe weights, revision pinning, and verbose debug.

## Performance Tips

- Leave `keep_model_loaded=true` for repeated use (avoids reload time).
- Set `keep_model_loaded=false` when memory release after each run is more important than reload latency.
- Shared model load, inference, switch, and unload operations are serialized to prevent concurrent cache mutation; simultaneous runs may wait for the current model owner.
- A failed inference evicts the cached model so the next run cannot reuse an uncertain model state.
- Use the 4B model if you are unsure about hardware limits.
- First run is slower due to download, the Transformers import, and weight initialization.
- Cancel in ComfyUI stops a running translation at the next generated token and leaves the loaded model usable. A model download or load cannot be cancelled; the node stops once it is done.

## VRAM Notes (Native Models)

- Rough starting point (varies by GPU, dtype, drivers, and context length):
  - 4B model: ~12 GB
  - 12B model: ~27 GB
  - 27B model: ~56 GB

## Quantization (bitsandbytes)

**Best-effort VRAM reduction** for running larger models (12B/27B) on consumer GPUs.

### How It Works

The `quantization` input allows you to load the model in lower precision using [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes):

| Mode | VRAM Reduction | Quality | Notes |
|------|----------------|---------|-------|
| `none` (default) | — | Best | Full precision (BF16/FP16) |
| `bnb-8bit` | up to ~50% | Good | 8-bit quantization |
| `bnb-4bit` | up to ~75% | Acceptable | 4-bit NF4 quantization |

The percentages describe the model weights; the saving in total GPU memory is smaller. In one check with the 4B model (Windows, CUDA, bitsandbytes 0.49.2), the node used about 8.2 GB of GPU memory with `none`, 5.2 GB with `bnb-8bit`, and 3.3 GB with `bnb-4bit`.

### Requirements and support boundary

- Install `bitsandbytes>=0.49.2` into the Python environment already used by ComfyUI: `python -m pip install -r requirements-quantization.txt`.
- Use the PyTorch and accelerator build supplied by ComfyUI. The optional install does not replace ComfyUI's PyTorch.
- Upstream BitsAndBytes requires Python 3.10+. Its PyTorch minimum depends on the BitsAndBytes version: 0.49.2 declares PyTorch 2.3 or newer, and 0.51.0 declares 2.6 or newer. This project declares its separately tested Python range in `pyproject.toml`.
- A host on CUDA 13.2 or newer needs a BitsAndBytes release that ships that build, such as 0.51.0. The documented minimum, 0.49.2, stops at CUDA 13.0.
- Official installation and platform tables: <https://huggingface.co/docs/bitsandbytes/installation>.

`bitsandbytes` is intentionally absent from base `requirements.txt`. Base installs and `quantization=none` do not import or require it.

Official upstream packages currently describe NVIDIA CUDA, AMD ROCm, Intel XPU, Intel HPU/Gaudi, CPU, and Apple Silicon/MPS paths. That upstream availability is not the same as project support. This release keeps TranslateGemma's BnB integration on the existing **CUDA-only, best-effort** path. ROCm, XPU, HPU, CPU, and MPS model loading remain deferred until this project has device-map, load, and inference evidence for each backend. Official Windows x86-64 wheels include CUDA 13.0 builds, and 0.51.0 adds 13.2 and newer, but this repository checks those wheels as packages only. Real quantized runs so far cover the 4B model with 0.49.2 on one Windows CUDA system.

### Troubleshooting

"TranslateGemma bitsandbytes mode ... only for this project's CUDA device path":

- The selected ComfyUI device is outside this project's currently verified integration path.
- Set `quantization=none` or select a CUDA device already supported by the active ComfyUI environment.

"bitsandbytes not installed":

- Install into the ComfyUI Python environment: `python -m pip install -r requirements-quantization.txt` or `python -m pip install "bitsandbytes>=0.49.2"`.
- Use only the [official BitsAndBytes installation guide](https://huggingface.co/docs/bitsandbytes/installation) and official PyPI packages.
- ComfyUI Desktop and Comfy-Desktop users should keep the host's PyTorch build. If installation or backend loading fails, use `quantization=none` or the 4B model.

"BitsAndBytesConfig not found":

- Reinstall this node's declared requirements in the ComfyUI Python environment; do not replace the host's PyTorch build.

"CUDA Setup failed" or "libbitsandbytes_cudaXXX not found" (import succeeds but loading fails):

- This means bitsandbytes was built for a different CUDA version or your GPU's compute capability is unsupported
- Set `quantization=none` as a workaround
- Report the fixed user-facing message and package versions; redact local paths, environment values, tokens, and native-loader details.

### Environment Variables (Advanced)

- `TRANSLATEGEMMA_BNB_4BIT_COMPUTE_DTYPE`: Force compute dtype for 4-bit (`bf16` or `fp16`). Default: auto-detect.
- `TRANSLATEGEMMA_BNB_4BIT_DOUBLE_QUANT`: Enable double quantization (`1` = enabled, `0` = disabled). Default: `1`.

### Limitations

- Quantization is **best-effort**: TranslateGemma official docs do not explicitly promise bitsandbytes support
- Translation quality may degrade slightly with quantization
- Project support is deliberately narrower than upstream: only the CUDA path is currently enabled, and it remains best-effort. Real-model checks so far cover the 4B model on one Windows CUDA system.
- ROCm, XPU, HPU, CPU, and MPS/Apple integration is deferred rather than implied by upstream wheel availability.

## Security / Reproducibility Notes

### Remote Code Policy

- The loader always starts with `trust_remote_code=False` and retries only when Transformers explicitly reports that repository custom code is required.
- Remote code is denied by default. Set `TRANSLATEGEMMA_ALLOW_REMOTE_CODE=1` only after reviewing the repository code.
- Optionally set `TRANSLATEGEMMA_REMOTE_CODE_ALLOWLIST=google/translategemma-4b-it,google/translategemma-12b-it` to require an exact repository match in addition to the explicit opt-in.
- Authentication, network, disk, dependency, safetensors, and generic model-loading errors never authorize remote code.

### Weight Format Policy

- Safetensors are required by default. Remote-code permission does not permit pickle-backed model weights.
- If a reviewed model is available only in a non-safetensors format, set `TRANSLATEGEMMA_ALLOW_UNSAFE_WEIGHTS=1` as a separate explicit opt-in.
- Non-safetensors weights can execute code while being deserialized. Enable this option only for a trusted, pinned model source.

### Revision Pinning

- Pin a specific commit revision for reproducibility via `TRANSLATEGEMMA_REVISION=<commit-hash>`, especially whenever remote code or non-safetensors weights are enabled.

### Debug Privacy

- By default, `debug=true` redacts sensitive data (user text content, full filesystem paths).
- `TRANSLATEGEMMA_VERBOSE_DEBUG=1` may expose user text and full filesystem paths in console logs. Enable it only for temporary local troubleshooting, and sanitize logs before sharing them.

### Download Recovery

- If a download is interrupted, the loader auto-resumes on next run.
- If corruption persists, stop ComfyUI, verify the exact selected root, and back up or remove only the affected `<repo_name>` folder before retrying. Shared roots may be outside the ComfyUI directory; do not delete the entire `LLM` or `TranslateGemma` tree.

## License

This repository is licensed under the MIT License (see `LICENSE`). TranslateGemma model weights are governed by Google's Gemma Terms of Use.
