import time
from contextlib import ExitStack
from dataclasses import replace
from typing import Any

import torch

from ..utils.chinese_convert import convert_chinese_variants, infer_chinese_variant
from ..utils.chinese_postedit import postedit_traditional_chinese
from ..utils.debug_utils import GenerationMeta, StopReason, is_verbose_debug, redact_path, redact_text
from ..utils.generation import (
    generate_translation, generation_limits, host_interrupt_types, model_input_device, move_inputs, resolve_input_budget,
)
from ..utils.image_inputs import (
    comfy_image_to_pil, image_inference_context, image_resize_mode, log_image_runtime,
    prepare_image_inputs, preprocess_image,
)
from ..utils.hf_load_policy import _SafeModelLoadError
from ..utils.language_detect import detect_source_lang_code
from ..utils.language_utils import get_language_code, get_language_names
from ..utils.long_text import find_overlap_length, split_paragraphs, trim_overlap, untranslated_tail
from ..utils.model_loader import (
    MODEL_REPOS, QUANTIZATION_OPTIONS, get_available_models, get_device, get_device_options,
    get_model_path, get_torch_dtype, load_model, serialized_model_access, unload_current_model,
)
from ..utils.node_inputs import TranslationRequest, derived_text_request, normalize_requests
from ..utils.prompt_builder import PromptMode
from ..utils.runtime_constants import (
    AUTO_CONTINUE_DUPLICATE_THRESHOLD, AUTO_CONTINUE_MAX_ROUNDS, AUTO_CONTINUE_MIN_INPUT_TOKENS,
    AUTO_CONTINUE_OVERLAP_WINDOW,
)
from ..utils.text_inputs import TextInputs, convert_chinese_only, log_text_runtime, prepare_text_inputs, text_language_codes


def _get_model_cache_context(repo_id: str) -> str:
    """Resolve a redacted, side-effect-free cache label for secondary error context."""
    if repo_id == "unknown":
        return "unknown"
    if not is_verbose_debug():
        # Normal diagnostics reveal only the public repo basename and avoid
        # re-scanning shared/network roots on every successful inference.
        return repo_id.rsplit("/", 1)[-1]
    try:
        return redact_path(get_model_path(repo_id))
    except Exception:
        # IMPORTANT: cache-path diagnostics must never replace the original
        # inference failure or disclose a malformed/private host path.
        return "unavailable"


class TranslateGemmaNode:
    """
    ComfyUI node for translating text using TranslateGemma models.
    Supports 4B, 12B, and 27B model sizes with 55 languages.

    Prompt Modes:
    - auto (default): Try structured format first, fall back to plain on failure
    - structured: Force structured chat-template format (fail loudly if unsupported)
    - plain: Force plain instruction format (no chat template)

    Token Limits (TG-003):
    - max_new_tokens: Control output length (0 = auto)
    - max_input_tokens: Control input truncation
    - truncate_input: Enable/disable input truncation
    - strict_context_limit: Clamp output to fit context window

    Memory Management (TG-004):
    - keep_model_loaded: Keep model in memory between runs (default True)
    - Single-model cache: Only one model in memory at a time
    """

    CATEGORY = "text/translation"
    FUNCTION = "translate"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("translated_text",)

    # Avoid ComfyUI per-item slicing (`slice_dict`) so we can safely normalize
    # edge-cases like connected inputs producing `[]` (empty batch) instead of
    # crashing the whole workflow before this node runs.
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True,)

    @classmethod
    def INPUT_TYPES(cls):
        languages = get_language_names()
        model_sizes = get_available_models()
        device_options = list(get_device_options())
        if "default" not in device_options:
            device_options.insert(0, "default")
        prompt_modes = PromptMode.get_values()
        return {
            "required": {
                "text": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Enter text to translate...",
                    "tooltip": "Built-in text input. Ignored when `external_text` is connected. Empty/whitespace returns empty output.",
                }),
                "target_language": (languages, {
                    "default": "English",
                    "tooltip": "Translation target language. Does not affect `chinese_conversion_only=true` (direction is controlled by `chinese_conversion_direction`).",
                }),
                "model_size": (model_sizes, {
                    "default": "4B",
                    "tooltip": "Model size: 4B (fastest) / 12B / 27B trade-off (speed vs quality vs VRAM). Gated HF repos require accepting Gemma terms + authentication (`hf auth login` or HF token env var).",
                }),
                "device": (device_options, {
                    "default": "default",
                    "tooltip": ("Device override (TG-015). default: use ComfyUI's active device. "
                        "cpu: force CPU. gpu:N: use the Nth host GPU option when available. "
                        "Invalid saved values fall back to default."),
                }),
            },
            "optional": {
                "image": ("IMAGE", {
                    "forceInput": True,
                    "tooltip": "If connected, uses multimodal path to translate text from the image. Requires explicit `source_language` (Auto Detect is not supported for images).",
                }),
                "image_enhance": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Mild contrast/sharpening to help small text visibility; may introduce artifacts on some images.",
                }),
                "image_resize_mode": (["letterbox", "processor", "stretch"], {
                    "default": "letterbox",
                    "tooltip": "letterbox: preserve aspect ratio (pad to 896×896, recommended). processor: official resize (may stretch). stretch: force 896×896 (may distort).",
                }),
                "image_two_pass": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Extract text from image first (source→source), then translate extracted text (more accurate, slower).",
                }),
                "source_language": (["Auto Detect"] + languages, {
                    "default": "Auto Detect",
                    "tooltip": "Auto Detect is supported for text only. Images require explicit source language. If you get wrong-language behavior, set this explicitly.",
                }),
                "external_text": ("STRING", {
                    "forceInput": True,
                    "tooltip": "When connected, overrides `text` even if empty. Intended for chaining from other nodes.",
                }),
                "prompt_mode": (prompt_modes, {
                    "default": "auto",
                    "tooltip": "auto: structured first, fallback to plain. structured: fail loudly if chat template unavailable. plain: instruction-only (no chat template).",
                }),
                "max_new_tokens": ("INT", {
                    "default": 512,
                    "min": 0, "max": 8192,
                    "step": 16,
                    # Some ComfyUI builds show the key instead of the label.
                    "label": "max_new_tokens (0 = auto)",
                    "display_name": "max_new_tokens (0 = auto)",
                    "tooltip": "0 = Auto. Maximum output tokens. Higher values allow longer outputs but increase latency; output is also clamped by the model context window.",
                }),
                "max_input_tokens": ("INT", {
                    "default": 2048,
                    "min": 0, "max": 8192,
                    "step": 64,
                    "label": "max_input_tokens (0 = auto)",
                    "display_name": "max_input_tokens (0 = auto)",
                    "tooltip": "0 = Auto. Input truncation limit (reserves room for output). Too low can break multimodal inputs/templates. Recommended 2048+ for long documents.",
                }),
                "truncate_input": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Truncate input if it exceeds max_input_tokens. Disable may cause OOM on long texts.",
                }),
                "strict_context_limit": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Clamp output so input+output stays within model context window.",
                }),
                "keep_model_loaded": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep model in memory between runs for faster repeated use; may keep VRAM allocated.",
                }),
                "debug": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable debug logging. Sensitive data is redacted by default; set TRANSLATEGEMMA_VERBOSE_DEBUG=1 for full details.",
                }),
                "chinese_conversion_only": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "OpenCC conversion only (Simplified↔Traditional) without loading the model. Text-only; image not supported.",
                }),
                "chinese_conversion_direction": (["auto_flip", "to_traditional", "to_simplified"], {
                    "default": "auto_flip",
                    "tooltip": "auto_flip: detect input variant and convert to opposite. to_traditional: force Simplified→Traditional. to_simplified: force Traditional→Simplified. Returns error if input is ambiguous with auto_flip.",
                }),
                "long_text_strategy": (["disable", "auto-continue", "segmented"], {
                    "default": "disable",
                    "tooltip": ("disable: default single-call behavior.\n"
                        "auto-continue: if the model stops early (<end_of_turn>) on long input, retry up to 2 rounds "
                        "to continue the translation and merge outputs (best-effort; slower).\n"
                        "segmented: split by blank lines and translate paragraph-by-paragraph, preserving paragraph "
                        "separators (most robust for very long documents; slowest)."),
                }),
                "quantization": (list(QUANTIZATION_OPTIONS), {
                    "default": "none",
                    "tooltip": ("Best-effort VRAM reduction using bitsandbytes (TG-014).\n"
                        "none: No quantization (default, full precision).\n"
                        "bnb-8bit: 8-bit quantization (~50% VRAM reduction).\n"
                        "bnb-4bit: 4-bit quantization (~75% VRAM reduction, NF4).\n"
                        "Requires: CUDA GPU + bitsandbytes installed. "
                        "Falls back to error with guidance if unavailable."),
                }),
            },
        }

    def translate(
        self,
        text: Any,
        target_language: Any,
        model_size: Any,
        device: Any = "default",  # TG-015
        image=None,
        image_enhance: Any = False,
        image_resize_mode: Any = "letterbox",
        image_two_pass: Any = True,
        source_language: Any = "Auto Detect",
        external_text: Any = None,
        prompt_mode: Any = "auto",
        max_new_tokens: Any = 512,
        max_input_tokens: Any = 2048,
        truncate_input: Any = True,
        strict_context_limit: Any = True,
        keep_model_loaded: Any = True,
        debug: Any = False,
        chinese_conversion_only: Any = False,
        chinese_conversion_direction: Any = "auto_flip",
        long_text_strategy: Any = "disable",
        quantization: Any = "none",  # TG-014
    ) -> tuple[list[str]]:
        return ([self._translate_one(request)[0] for request in normalize_requests(locals())],)

    @serialized_model_access
    def _translate_one(
        self, request: TranslationRequest, *, retry_plain_on_empty: bool = True,
        eot_relaxed_retry: bool = False,
    ) -> tuple[str]:
        if request.chinese_conversion_only:
            return convert_chinese_only(
                text=request.text, external_text=request.external_text, image=request.image,
                conversion_direction=request.chinese_conversion_direction, debug=request.debug,
                infer_chinese_variant=infer_chinese_variant, convert_chinese_variants=convert_chinese_variants,
            )
        if request.image is not None:
            return self._translate_image(request)

        input_text = request.external_text if request.external_text is not None else request.text
        if not input_text or not input_text.strip():
            return ("",)
        if request.long_text_strategy == "segmented":
            return (self._segmented_translate(request, input_text),)

        source_code, target_code = text_language_codes(request, input_text)
        model_size, device, debug = request.model_size, request.device, request.debug
        t_load_start = time.time()
        model, processor = load_model(model_size, quantization=request.quantization, device_override=device)
        t_load_s = time.time() - t_load_start
        tokenizer = getattr(processor, "tokenizer", processor)
        if request.max_input_tokens == 0:
            request = replace(request, max_input_tokens=resolve_input_budget(tokenizer, request))
        input_device = model_input_device(model)
        resolved_device = get_device(device)
        dtype = get_torch_dtype(resolved_device)
        log_text_runtime(
            request, model, processor, tokenizer, input_device=input_device,
            resolved_device=resolved_device, dtype=dtype, t_load_s=t_load_s,
            source_code=source_code, target_code=target_code,
        )
        prepared = prepare_text_inputs(processor, tokenizer, request, input_text, source_code, target_code)
        raw_input_len, actual_input_len = prepared.raw_tokens, prepared.actual_tokens
        requested_max_new_tokens, limits = generation_limits(
            tokenizer, request, actual_input_len, request.max_input_tokens,
        )
        # Check if we have room for generation
        if limits["effective_max_new_tokens"] == 0:
            warning_msg = (
                f"[TranslateGemma] Input too long ({raw_input_len} tokens) - "
                f"no room for generation within context limit ({limits['context_limit']})"
            )
            print(warning_msg)
            return (f"[Error: Input too long - {raw_input_len} tokens exceeds context limit]",)

        inputs = move_inputs(prepared.inputs, input_device, dtype)
        model.eval()
        # Build context for error messages (TG-008)
        # Include repo_id/device/dtype/cache_dir as per TG-008 requirements
        repo_id = MODEL_REPOS.get(model_size) or "unknown"
        cache_dir = _get_model_cache_context(repo_id)
        inference_context = (
            f"model_size: {model_size} | repo_id: {repo_id} | "
            f"device_override: {device} | resolved_device: {resolved_device} | "
            f"dtype: {dtype} | cache_dir: {cache_dir} | "
            f"user_max_new_tokens: {request.max_new_tokens} | "
            f"requested_max_new_tokens: {requested_max_new_tokens} | "
            f"effective_max_new_tokens: {limits['effective_max_new_tokens']} | "
            f"raw_input_tokens: {raw_input_len} | actual_input_tokens: {actual_input_len} | "
            f"truncate: {request.truncate_input} | strict_limit: {request.strict_context_limit}"
        )

        try:
            translated_text, gen_meta = generate_translation(
                model, processor, tokenizer, inputs, limits["effective_max_new_tokens"],
                eot_relaxed_retry=eot_relaxed_retry, debug=debug,
            )
            translated_text = postedit_traditional_chinese(
                translated_text.strip(), target_lang_code=target_code, debug=debug
            )
            translated_text = translated_text.strip()
            return self._text_result(
                request, input_text, prepared, translated_text, gen_meta,
                retry_plain_on_empty=retry_plain_on_empty, eot_relaxed_retry=eot_relaxed_retry,
            )
        except host_interrupt_types():
            # A cancel between two tokens is not a failure: no eviction, no wrapping.
            raise
        except Exception as e:
            # A failed inference may leave the model/device in an unknown state.
            # Evict even when keep_model_loaded=True so it cannot become a stale hit.
            unload_current_model()
            raise RuntimeError(f"Translation failed: {e}\n[Context] {inference_context}") from e
        finally:
            # TG-004: Unload model if keep_model_loaded is False
            if not request.keep_model_loaded:
                unload_current_model()

    def _text_result(
        self, request: TranslationRequest, input_text: str, prepared: TextInputs,
        translated_text: str, gen_meta: GenerationMeta, *,
        retry_plain_on_empty: bool, eot_relaxed_retry: bool,
    ) -> tuple[str]:
        mode = prepared.mode
        raw_input_len, actual_input_len = prepared.raw_tokens, prepared.actual_tokens
        # TG-047: Guard against empty model outputs (e.g., immediate <end_of_turn>).
        # This can happen for some language pairs/prompts and will silently break downstream nodes.
        if not translated_text:
            # Only auto-retry in auto mode; structured mode should remain strict.
            if mode == PromptMode.AUTO and retry_plain_on_empty:
                # Change only the prompt and retry state; the resolved input cap and strategy must survive.
                if not eot_relaxed_retry:
                    print(
                        "[TranslateGemma] WARNING: Model returned empty output "
                        f"(stop_reason={gen_meta.stop_reason.value}, generated_tokens={gen_meta.generated_tokens}). "
                        "Retrying with relaxed <end_of_turn> stopping."
                    )
                    return self._translate_one(
                        replace(request, prompt_mode=PromptMode.AUTO.value),
                        eot_relaxed_retry=True,
                    )
                print(
                    "[TranslateGemma] WARNING: Model returned empty output "
                    f"(stop_reason={gen_meta.stop_reason.value}, generated_tokens={gen_meta.generated_tokens}). "
                    "Retrying with prompt_mode=plain."
                )
                return self._translate_one(
                    replace(request, prompt_mode=PromptMode.PLAIN.value),
                    retry_plain_on_empty=False,
                )
            if mode == PromptMode.STRUCTURED:
                return (
                    "[Error: Model returned empty output in structured mode. "
                    "Try prompt_mode=plain or prompt_mode=auto.]",
                )
            # Plain mode (or already retried): return an explicit error string to avoid silent downstream failures.
            return (
                "[Error: Model returned empty output. "
                "Try increasing max_new_tokens or switching prompt_mode.]",
            )

        # TG-050: Auto-continue strategy for long inputs that stopped early
        if (
            request.long_text_strategy == "auto-continue"
            and gen_meta.stop_reason == StopReason.END_OF_TURN
            and translated_text
            and actual_input_len >= AUTO_CONTINUE_MIN_INPUT_TOKENS
            and not (request.truncate_input and raw_input_len > actual_input_len)
        ):
            if request.debug:
                print(
                    f"[TranslateGemma] Auto-continue triggered: "
                    f"stop_reason={gen_meta.stop_reason.value}, "
                    f"input_tokens={actual_input_len}, output_chars={len(translated_text)}"
                )
            translated_text = self._auto_continue_translate(
                request, initial_output=translated_text, input_text=input_text,
                actual_input_tokens=actual_input_len,
            )
        return (translated_text,)

    @serialized_model_access
    def _translate_image(self, request: TranslationRequest, *, eot_relaxed_retry: bool = False) -> tuple[str]:
        source_language, target_language = request.source_language, request.target_language
        model_size, device, debug = request.model_size, request.device, request.debug
        # The official template requires an explicit source_lang_code; OCR-free auto-detect
        # is not supported. Require the user to select a source language for images.
        if source_language == "Auto Detect":
            return (
                "[Error: Image translation requires an explicit source_language. "
                "Auto Detect is not supported by the official TranslateGemma chat template.]",
            )

        t_load_start = time.time()
        model, processor = load_model(model_size, quantization=request.quantization, device_override=device)
        t_load_s = time.time() - t_load_start
        tokenizer = getattr(processor, "tokenizer", processor)
        input_device = model_input_device(model)
        if debug:
            log_image_runtime(device, input_device, t_load_s, get_device)
        target_code = get_language_code(target_language)
        source_code = get_language_code(source_language)
        resize_mode = image_resize_mode(request)
        extracting = request.image_two_pass and source_code != target_code
        # Optional two-pass strategy to reduce hallucinations:
        # Pass 1: "extract" by translating image from source → source.
        # Pass 2: translate extracted text via the normal text path.
        target_code_for_image = target_code
        if extracting:
            target_code_for_image = source_code
            if debug:
                print(
                    "[TranslateGemma] Image two-pass enabled: "
                    f"extract_target_lang_code={target_code_for_image}, final_target_lang_code={target_code}"
                )

        effective_max_input_tokens = resolve_input_budget(tokenizer, request, image=True)
        preprocessed_image = preprocess_image(self._comfy_image_to_pil(request.image), request, resize_mode)
        repo_id = MODEL_REPOS.get(model_size) or "unknown"
        resolved_device = get_device(device)
        dtype = get_torch_dtype(resolved_device)
        cache_dir = _get_model_cache_context(repo_id)
        inference_context = image_inference_context(
            request, repo_id, resolved_device, dtype, cache_dir, effective_max_input_tokens,
            source_code, target_code, target_code_for_image,
        )

        image_files = ExitStack()
        try:
            inputs = prepare_image_inputs(
                processor, preprocessed_image, request, source_code, target_code_for_image,
                effective_max_input_tokens, repo_id, cache_dir, image_files,
            )
            inputs = move_inputs(inputs, input_device, dtype)
            input_len = int(inputs["input_ids"].shape[1])
            _, limits = generation_limits(
                tokenizer, request, input_len, effective_max_input_tokens,
                image=True, extracting=extracting,
            )
            if limits["effective_max_new_tokens"] == 0:
                return (f"[Error: Input too long - {input_len} tokens exceeds context limit]",)
            model.eval()
            translated_text, gen_meta = generate_translation(
                model, processor, tokenizer, inputs, limits["effective_max_new_tokens"],
                eot_relaxed_retry=eot_relaxed_retry, debug=debug, image=True,
            )
            image_result = translated_text.strip()
            if not image_result:
                # Risk fix (#4): avoid silent empty-string success on image path.
                # Retry once with relaxed <end_of_turn> handling (same idea as text path),
                # then return an explicit error string so downstream nodes don't see a
                # misleading "successful but empty" output.
                if not eot_relaxed_retry:
                    print(
                        "[TranslateGemma] WARNING: Image translation returned empty output "
                        f"(stop_reason={gen_meta.stop_reason.value}, generated_tokens={gen_meta.generated_tokens}). "
                        "Retrying with relaxed <end_of_turn> stopping."
                    )
                    return self._translate_image(replace(request), eot_relaxed_retry=True)
                return (
                    "[Error: Image translation returned empty output. "
                    "Try setting an explicit source_language, enabling image_two_pass, "
                    "or increasing max_new_tokens.]",
                )

            if extracting:
                if debug:
                    # TG-028: Redact extracted text unless verbose debug enabled
                    preview = redact_text(image_result) if not is_verbose_debug() else (
                        image_result if len(image_result) <= 200 else image_result[:200] + "..."
                    )
                    print(f"[TranslateGemma] Extracted text (pass 1): {preview}")

                # Pass two uses the original user cap and disables long-text orchestration.
                return self._translate_one(
                    derived_text_request(request, image_result, prompt_mode="auto", image_two_pass=False)
                )

            # Single-pass output: enforce Traditional script when targeting zh_Hant.
            image_result = postedit_traditional_chinese(
                image_result, target_lang_code=target_code, debug=debug
            )
            return (image_result,)
        except host_interrupt_types():
            raise
        except Exception as e:
            # Keep error recovery inside the same lifecycle ownership interval.
            unload_current_model()
            hint = ""
            if source_language == "Auto Detect":
                hint = (
                    "Note: Image translation may require an explicit `source_language` "
                    "(the official template requires source_lang_code)."
                )
            raise RuntimeError(
                f"Image translation failed: {e}\n{hint}\n[Context] {inference_context}"
            ) from e
        finally:
            image_files.close()
            if not request.keep_model_loaded:
                unload_current_model()

    def _auto_continue_translate(
        self, request: TranslationRequest, *, initial_output: str, input_text: str,
        actual_input_tokens: int,
    ) -> str:
        accumulated = initial_output
        debug = request.debug
        parts = split_paragraphs(input_text)
        # Only whole missing paragraphs are continued; a complete translation is never extended.
        missing = untranslated_tail(parts, accumulated)
        if missing is None:
            return accumulated
        # Resolve once, from the original input: a tail or a translation must never decide it.
        if request.source_language == "Auto Detect":
            source_code = detect_source_lang_code(input_text)
        else:
            source_code = get_language_code(request.source_language)
        resolved = replace(request, source_language=source_code)

        for round_num in range(1, AUTO_CONTINUE_MAX_ROUNDS + 1):
            done, separator, tail = missing
            if debug:
                print(f"[TranslateGemma] Long text strategy: auto-continue (round {round_num}/{AUTO_CONTINUE_MAX_ROUNDS})")

            try:
                result = self._translate_one(derived_text_request(resolved, tail, prompt_mode=request.prompt_mode))
                continuation = result[0] if result else ""
            except host_interrupt_types():
                raise
            except Exception as e:
                if debug:
                    print(f"[TranslateGemma] Auto-continue round {round_num} failed: {e}")
                break

            # Check for empty output
            if not continuation or not continuation.strip():
                if debug:
                    print(f"[TranslateGemma] Auto-continue round {round_num}: empty continuation, stopping")
                break

            # Check for error messages
            if continuation.startswith("[Error:"):
                if debug:
                    print(f"[TranslateGemma] Auto-continue round {round_num}: error in continuation, stopping")
                break

            # Check for high overlap (duplicate detection)
            # Use suffix-prefix overlap detection which works better for CJK
            continuation_stripped = continuation.strip()
            if len(continuation_stripped) > 0 and len(accumulated) > 0:
                # Use tail window for overlap detection
                tail_window = accumulated[-AUTO_CONTINUE_OVERLAP_WINDOW:] if len(accumulated) > AUTO_CONTINUE_OVERLAP_WINDOW else accumulated
                overlap_len = find_overlap_length(
                    tail_window, continuation_stripped, min_length=20  # Lower threshold for duplicate detection
                )
                overlap_ratio = overlap_len / len(continuation_stripped) if len(continuation_stripped) > 0 else 0.0

                if overlap_ratio > AUTO_CONTINUE_DUPLICATE_THRESHOLD:
                    if debug:
                        print(
                            f"[TranslateGemma] Auto-continue round {round_num}: "
                            f"high overlap ({overlap_ratio:.1%}, {overlap_len} chars), stopping"
                        )
                    break

            # Trim overlap and append
            trimmed_continuation = trim_overlap(accumulated, continuation_stripped, debug=debug)
            if trimmed_continuation:
                if trimmed_continuation == continuation_stripped:
                    accumulated = accumulated + separator + trimmed_continuation
                # A trimmed overlap continues the same sentence: join with a space where needed.
                elif accumulated and not accumulated[-1].isspace() and not accumulated[-1] in "。！？.!?,;:":
                    accumulated = accumulated + " " + trimmed_continuation
                else:
                    accumulated = accumulated + trimmed_continuation

            if debug:
                print(
                    f"[TranslateGemma] Auto-continue round {round_num}: "
                    f"added {len(trimmed_continuation)} chars, total={len(accumulated)}"
                )

            missing = untranslated_tail(parts, accumulated)
            if missing is None or missing[0] <= done:
                break

        return accumulated

    def _segmented_translate(self, request: TranslationRequest, input_text: str) -> str:
        debug = request.debug
        parts = split_paragraphs(input_text)
        total = sum(1 for part in parts if part.strip())

        if debug:
            print(f"[TranslateGemma] Long text strategy: segmented ({total} paragraphs)")

        translated_parts = []
        segment_index = 0
        failed = 0
        last_error: Exception | None = None
        last_error_text = ""
        interrupts = host_interrupt_types()

        for part in parts:
            # Check if this is a separator (blank lines)
            if not part.strip():
                # Preserve separator as-is
                translated_parts.append(part)
                continue

            segment_index += 1
            if debug:
                print(f"[TranslateGemma] Segmented: translating segment {segment_index}")

            try:
                result = self._translate_one(
                    derived_text_request(request, part, prompt_mode=request.prompt_mode)
                )
                translated = result[0] if result else part
            except (_SafeModelLoadError, *interrupts):
                # Every later paragraph would fail the same way, or the user asked to stop.
                raise
            except Exception as e:
                if debug:
                    print(f"[TranslateGemma] Segmented segment {segment_index} failed: {e}")
                last_error = e
            else:
                if not translated.startswith("[Error:"):
                    translated_parts.append(translated)
                    continue
                last_error_text = translated

            # Error text must never enter the translation; keep the source paragraph.
            failed += 1
            translated_parts.append(part)

        if total and failed == total:
            if last_error is not None:
                raise last_error
            return last_error_text
        if failed:
            kind = type(last_error).__name__ if last_error is not None else "error result"
            print(
                f"[TranslateGemma] WARNING: {failed} of {total} segmented paragraphs failed "
                f"and kept their original text ({kind})."
            )

        return "".join(translated_parts)

    _comfy_image_to_pil = staticmethod(comfy_image_to_pil)


# Node class mappings for this module
NODE_CLASS_MAPPINGS = {
    "TranslateGemma": TranslateGemmaNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TranslateGemma": "TranslateGemma",
}
