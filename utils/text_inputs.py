from dataclasses import dataclass
from typing import Any, Callable

import torch

from .chinese_convert import is_chinese_variant_code
from .debug_utils import is_verbose_debug, log_runtime_capabilities_once, log_truncation_event
from .language_detect import detect_source_lang_code
from .language_utils import get_language_code
from .node_inputs import TranslationRequest
from .prompt_builder import (
    PLAIN_TURN_CLOSING,
    PromptMode,
    build_structured_messages,
    probe_tokenizer_capabilities,
    render_prompt,
)
from .template_guard import StructuredTruncationError, check_structured_generation_prompt
from .truncation_compat import build_structured_inputs_with_truncation, tokenizer_truncation_side


@dataclass(frozen=True)
class TextInputs:
    inputs: Any
    mode: PromptMode
    raw_tokens: int
    actual_tokens: int


def text_language_codes(request: TranslationRequest, input_text: str) -> tuple[str, str]:
    source_language, target_language, debug = request.source_language, request.target_language, request.debug
    target_code = get_language_code(target_language)
    # TranslateGemma's official chat template requires an explicit source_lang_code
    # (the model card does not define "auto"). For Auto Detect, do local detection.
    if source_language != "Auto Detect":
        source_code = get_language_code(source_language)
    else:
        source_code = detect_source_lang_code(input_text)
        if debug:
            print(f"[TranslateGemma] Auto-detected source_lang_code={source_code}")

    # Heuristic warning for Chinese script variants: users often set the wrong source variant
    # (e.g. choose Traditional but provide Simplified input), which can lead to "no-op" output
    # or script mismatch. Only warn when the user explicitly selected a Chinese variant.
    if source_language != "Auto Detect" and source_code in {"zh", "zh_Hant"}:
        detected_variant = detect_source_lang_code(input_text, fallback=source_code)
        if detected_variant in {"zh", "zh_Hant"} and detected_variant != source_code:
            print(
                "[TranslateGemma] WARNING: source_language may not match the input script. "
                f"selected_source_lang_code={source_code}, detected_source_lang_code={detected_variant}. "
                "If you want Simplified↔Traditional conversion, set source_language=Auto Detect (recommended) "
                "or select the correct Chinese variant explicitly."
            )
    return source_code, target_code


def log_text_runtime(
    request: TranslationRequest, model: Any, processor: Any, tokenizer: Any, *,
    input_device: Any, resolved_device: Any, dtype: Any, t_load_s: float,
    source_code: str, target_code: str,
) -> None:
    device, debug = request.device, request.debug
    log_runtime_capabilities_once(processor, tokenizer, debug=debug)

    if debug:
        cuda_available = torch.cuda.is_available()
        cuda_name = None
        if cuda_available:
            try:
                cuda_name = torch.cuda.get_device_name(torch.cuda.current_device())
            except Exception:
                cuda_name = "unknown"

        hf_device_map = getattr(model, "hf_device_map", None)
        print(
            "[TranslateGemma] Runtime info: "
            f"torch={getattr(torch, '__version__', 'unknown')}, "
            f"cuda_available={cuda_available}, cuda_device={cuda_name}, "
            f"device_override={device}, resolved_device={resolved_device}, "
            f"model_input_device={input_device}, "
            f"hf_device_map={'present' if hf_device_map else 'none'}, "
            f"dtype={dtype}, load_time_s={t_load_s:.2f}"
        )
        print(
            "[TranslateGemma] Language codes: "
            f"source_lang_code={source_code}, target_lang_code={target_code}"
        )


def _structured_inputs(processor, tokenizer, input_text, source_code, target_code, mode, request):
    max_input_tokens, truncate_input, debug = request.max_input_tokens, request.truncate_input, request.debug
    used_path = "unknown"
    inputs = None
    raw_input_len = None
    actual_input_len = None
    try:
        if mode != PromptMode.PLAIN and hasattr(processor, "apply_chat_template"):
            # IMPORTANT: Avoid truncating the whole templated prompt. If truncation cuts off the
            # end-of-turn + generation prompt tokens, the model may continue the user's text
            # (often in the source language), causing target-language drift (Case T3).
            # Instead, truncate only the user-provided text so the template wrapper remains intact.
            # TG-042/TG-053: Use the shared helper so structured truncation behavior
            # stays in one place (reduces drift/regression risk vs. duplicated logic).
            structured_inputs, trunc_meta = build_structured_inputs_with_truncation(
                processor=processor,
                tokenizer=tokenizer,
                input_text=input_text,
                target_lang_code=target_code,
                source_lang_code=source_code,
                max_input_tokens=int(max_input_tokens),
                truncate_input=bool(truncate_input),
                build_messages_fn=build_structured_messages,
                debug=debug,
            )
            inputs = structured_inputs
            raw_input_len = int(trunc_meta.raw_input_tokens or 0)
            actual_input_len = int(trunc_meta.actual_input_tokens or 0) if trunc_meta.actual_input_tokens else None
            overhead_len = int(trunc_meta.overhead_tokens or 0)

            # TG-051: If we didn't need to truncate, treat the actual templated input
            # length as authoritative to avoid false-positive truncation warnings from
            # tiny tokenizer counting differences.
            if not trunc_meta.was_truncated and actual_input_len is not None:
                raw_input_len = int(actual_input_len)
            used_path = "processor.apply_chat_template(structured)"

            # TG-034: Validate structured generation prompt wrapper
            # Only run guard when truncation occurred (raw > actual)
            guard_outcome = None
            if truncate_input and raw_input_len and actual_input_len and int(raw_input_len) > int(actual_input_len):
                input_ids = inputs["input_ids"] if inputs else None
                wrapper_ok = check_structured_generation_prompt(tokenizer, input_ids) if input_ids is not None else False
                if not wrapper_ok:
                    if mode == PromptMode.STRUCTURED:
                        # Strict mode: fail loudly
                        guard_outcome = "error"
                        raise StructuredTruncationError(
                            "Structured truncation removed the required generation wrapper. "
                            "Increase max_input_tokens, disable truncation, or use prompt_mode=plain."
                        )
                    else:
                        # Auto mode: warn and fallback to plain
                        guard_outcome = "fallback"
                        print(
                            "[TranslateGemma] WARNING (TG-034): Structured truncation removed "
                            "required template markers. Falling back to plain prompt."
                        )
                        inputs = None  # Trigger fallback
                        used_path = "unknown"
                else:
                    guard_outcome = "pass"

                # TG-042: Log structured truncation with unified format
                log_truncation_event(
                    path_used="structured",
                    raw_input_tokens=raw_input_len,
                    actual_input_tokens=actual_input_len,
                    max_input_tokens=max_input_tokens,
                    overhead_tokens=overhead_len,
                    guard_outcome=guard_outcome,
                    debug=True,  # Always log truncation events (quality-impacting)
                )
                print(
                    "[TranslateGemma] WARNING: Input was truncated to fit max_input_tokens. "
                    "Translation may be incomplete."
                )
    except StructuredTruncationError:
        raise  # Re-raise guard errors
    except Exception as e:
        if mode == PromptMode.STRUCTURED:
            raise RuntimeError(
                "Structured mode requested but processor.apply_chat_template failed."
            ) from e
        inputs = None
    return inputs, raw_input_len, actual_input_len, used_path


def _plain_inputs(tokenizer, input_text, source_code, target_code, mode, request):
    max_input_tokens, truncate_input, debug = request.max_input_tokens, request.truncate_input, request.debug
    # Fallback to prompt-string rendering (older/unsupported stacks).
    if debug and mode != PromptMode.PLAIN:
        capabilities = probe_tokenizer_capabilities(tokenizer, debug=True)
        print(f"[TranslateGemma] Tokenizer capabilities: {capabilities}")

    prompt = render_prompt(
        tokenizer=tokenizer,
        input_text=input_text,
        target_lang_code=target_code,
        source_lang_code=source_code,
        mode=mode,
        debug=debug,
    )

    if debug:
        print(f"[TranslateGemma] Prompt rendered via fallback, mode={mode.value}, length={len(prompt)}")
        # TG-028: Redact prompt content unless verbose debug enabled
        if is_verbose_debug():
            preview = prompt[:50] + "..." + prompt[-50:] if len(prompt) > 100 else prompt
            print(f"[TranslateGemma] Prompt preview: {preview}")

    # A rendered chat template already starts with BOS; special tokens would add a second one.
    bos = getattr(tokenizer, "bos_token", None)
    special = {"add_special_tokens": False} if bos and prompt.startswith(bos) else {}

    if truncate_input:
        # Right truncation would cut the open model turn, so its tokens are set aside here
        # and written back over the end of the truncated ids.
        closing_ids = []
        if prompt.endswith(PLAIN_TURN_CLOSING):
            closing_ids = list(tokenizer(PLAIN_TURN_CLOSING, add_special_tokens=False)["input_ids"])
            # A smaller limit still keeps the closing part and one token before it.
            max_input_tokens = max(int(max_input_tokens), len(closing_ids) + 1)
        old_truncation_side = getattr(tokenizer, "truncation_side", None)
        if old_truncation_side and old_truncation_side != "right" and debug:
            print(
                "[TranslateGemma] Forcing tokenizer.truncation_side='right' "
                "(to preserve instruction tokens under truncation)"
            )
        with tokenizer_truncation_side(tokenizer, "right"):
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
                **special,
            )
            actual_input_len = int(inputs["input_ids"].shape[1])
            raw_input_len = actual_input_len

            if actual_input_len == int(max_input_tokens):
                probe_max = int(max_input_tokens) + 1024
                probe_result = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=probe_max,
                    **special,
                )
                raw_input_len = int(probe_result["input_ids"].shape[1])
        if closing_ids and raw_input_len > actual_input_len:
            row = inputs["input_ids"][0]
            row[-len(closing_ids):] = closing_ids if isinstance(row, list) else row.new_tensor(closing_ids)
    else:
        inputs = tokenizer(prompt, return_tensors="pt", **special)
        actual_input_len = int(inputs["input_ids"].shape[1])
        raw_input_len = actual_input_len

    used_path = "tokenizer(prompt)"
    return inputs, raw_input_len, actual_input_len, used_path


def prepare_text_inputs(
    processor: Any, tokenizer: Any, request: TranslationRequest, input_text: str,
    source_code: str, target_code: str,
) -> TextInputs:
    prompt_mode, debug = request.prompt_mode, request.debug
    max_input_tokens, truncate_input = request.max_input_tokens, request.truncate_input
    # Prompt mode handling
    try:
        mode = PromptMode(prompt_mode or "auto")
    except ValueError:
        print(f"[TranslateGemma] Invalid prompt_mode '{prompt_mode}', falling back to 'auto'")
        mode = PromptMode.AUTO
    inputs, raw_input_len, actual_input_len, used_path = _structured_inputs(
        processor, tokenizer, input_text, source_code, target_code, mode, request,
    )
    if inputs is None:
        inputs, raw_input_len, actual_input_len, used_path = _plain_inputs(
            tokenizer, input_text, source_code, target_code, mode, request,
        )
    actual_input_len = actual_input_len or int(inputs["input_ids"].shape[1])
    raw_input_len = raw_input_len or actual_input_len
    if debug:
        print(
            f"[TranslateGemma] Text path: {used_path}, "
            f"raw_input_tokens={raw_input_len}, actual_input_tokens={actual_input_len}"
        )

    # TG-042: Use unified truncation logging format
    if truncate_input and raw_input_len and actual_input_len and int(raw_input_len) > int(actual_input_len):
        # Structured path is already logged above (with overhead + guard outcome).
        # Only log here for plain fallback tokenization.
        if used_path == "tokenizer(prompt)":
            log_truncation_event(
                path_used="plain",
                raw_input_tokens=raw_input_len,
                actual_input_tokens=actual_input_len,
                max_input_tokens=max_input_tokens,
                overhead_tokens=None,
                guard_outcome=None,
                debug=True,  # Always log truncation events (quality-impacting)
            )
            print(
                "[TranslateGemma] WARNING: Input was truncated to fit max_input_tokens. "
                "Translation may be incomplete."
            )
    return TextInputs(inputs, mode, raw_input_len, actual_input_len)


def convert_chinese_only(
    text: str,
    external_text: str | None,
    image,
    conversion_direction: str,
    debug: bool,
    *,
    infer_chinese_variant: Callable,
    convert_chinese_variants: Callable,
) -> tuple[str]:
    """
    TG-038: Fast-path Chinese variant conversion using OpenCC (no model load).

    This method performs deterministic Simplified ↔ Traditional conversion
    without loading any translation model. It uses OpenCC's phrase-level
    dictionaries followed by character-level fallback.

    Args:
        text: Text from the built-in input field
        external_text: Optional external text input
        image: Image input (must be None for conversion-only)
        conversion_direction: Direction selector (auto_flip/to_traditional/to_simplified)
        debug: Enable debug logging

    Returns:
        Tuple containing converted text
    """
    # Reject image input for conversion-only mode
    if image is not None:
        return (
            "[Error: chinese_conversion_only mode is text-only. "
            "Disconnect the image input to use conversion-only mode, "
            "or disable chinese_conversion_only for image translation.]",
        )

    # TG-009: Use external text if connected (is not None), otherwise use built-in text
    input_text = external_text if external_text is not None else text

    if not input_text or not input_text.strip():
        return ("",)

    # Determine target_lang_code based on conversion_direction
    target_code: str | None = None

    if conversion_direction == "to_traditional":
        target_code = "zh_Hant"
        if debug:
            print("[TranslateGemma] Conversion-only: forced direction → Traditional (s2t)")

    elif conversion_direction == "to_simplified":
        target_code = "zh"
        if debug:
            print("[TranslateGemma] Conversion-only: forced direction → Simplified (t2s)")

    elif conversion_direction == "auto_flip":
        # Auto-detect input variant and flip to opposite
        try:
            inferred_variant = infer_chinese_variant(input_text, debug=debug)
        except ImportError as e:
            return (f"[Error: {e}]",)

        if inferred_variant is None:
            # Ambiguous input
            return (
                "[Error: Input variant ambiguous. Cannot determine if text is "
                "Simplified or Traditional Chinese.\n"
                "Select chinese_conversion_direction='to_traditional' or 'to_simplified' "
                "to force direction.]",
            )

        # Flip: if input is Simplified → output Traditional, and vice versa
        if inferred_variant == "zh":
            target_code = "zh_Hant"
            if debug:
                print(
                    "[TranslateGemma] Conversion-only auto_flip: "
                    "detected Simplified → converting to Traditional"
                )
        else:  # zh_Hant
            target_code = "zh"
            if debug:
                print(
                    "[TranslateGemma] Conversion-only auto_flip: "
                    "detected Traditional → converting to Simplified"
                )
    else:
        return (
            f"[Error: Invalid chinese_conversion_direction='{conversion_direction}'. "
            f"Expected 'auto_flip', 'to_traditional', or 'to_simplified'.]",
        )

    # Perform conversion
    try:
        converted = convert_chinese_variants(
            text=input_text,
            target_lang_code=target_code,
            debug=debug,
        )
        return (converted.strip(),)
    except ImportError as e:
        # OpenCC not installed
        return (f"[Error: {e}]",)
    except ValueError as e:
        # Invalid target language
        return (f"[Error: {e}]",)
    except Exception as e:
        return (f"[Error: Chinese conversion failed: {e}]",)
