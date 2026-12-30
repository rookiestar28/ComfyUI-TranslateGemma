import os
import time
from typing import Any

import torch

from .context_utils import compute_effective_limits, get_context_limit, suggest_max_new_tokens
from .debug_utils import GenerationMeta, infer_stop_reason, log_stop_reason
from .node_inputs import TranslationRequest
from .runtime_constants import (
    IMAGE_EXTRACTION_MAX_TOKENS, IMAGE_MIN_INPUT_TOKENS,
    get_generation_heuristic_cap, get_repeat_guard_params,
)


def _clamp_int(value: int, min_val: int, max_val: int) -> int:
    return max(min_val, min(max_val, int(value)))


def _get_env_int_optional(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _suggest_auto_max_new_tokens(tokenizer, input_len: int) -> int:
    """
    Auto sizing for max_new_tokens=0.

    Uses the translation heuristic in utils/context_utils.py, but caps the
    suggestion to the remaining context budget (context_limit - input_len).

    Optional hard cap: TRANSLATEGEMMA_AUTO_MAX_NEW_TOKENS_MAX
    """
    context_limit = int(get_context_limit(tokenizer))
    available = max(int(context_limit) - int(input_len), 0)

    env_cap = _get_env_int_optional("TRANSLATEGEMMA_AUTO_MAX_NEW_TOKENS_MAX")
    if env_cap is not None:
        env_cap = _clamp_int(env_cap, 64, 8192)
        available = min(int(available), int(env_cap))

    return int(suggest_max_new_tokens(int(input_len), max_suggested=int(available)))


def _get_generation_eos_token_ids(tokenizer, debug: bool = False, include_end_of_turn: bool = True):
    """
    Best-effort EOS token ids for TranslateGemma chat templates.

    TranslateGemma often uses `<end_of_turn>` as the turn terminator. Some stacks
    may not emit the tokenizer's `eos_token_id` reliably for short completions,
    so we include `<end_of_turn>` as an additional stop token when available.
    """
    eos_ids: list[int] = []

    base_eos = getattr(tokenizer, "eos_token_id", None)
    if base_eos is not None:
        if isinstance(base_eos, (list, tuple)):
            eos_ids.extend([int(x) for x in base_eos if x is not None])
        else:
            eos_ids.append(int(base_eos))

    # Gemma / TranslateGemma chat templates typically use this marker.
    if include_end_of_turn:
        try:
            end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if end_of_turn_id is not None and (unk_id is None or int(end_of_turn_id) != int(unk_id)):
                eos_ids.append(int(end_of_turn_id))
        except Exception:
            pass

    eos_ids = sorted(set(eos_ids))
    if debug and eos_ids:
        print(f"[TranslateGemma] Generation stop token ids: {eos_ids}")
    return eos_ids or None


def _build_degeneracy_stopping_criteria(prompt_len: int, debug: bool = False):
    """
    Add a lightweight guard to stop pathological repetitions (e.g., '리리리리...').

    This does not replace correct EOS handling; it is a safety net when the model
    fails to emit EOS/end-of-turn markers and starts looping.

    TG-040: Parameters are now configurable via environment variables:
    - TRANSLATEGEMMA_REPEAT_GUARD_WINDOW: detection window size (default 12)
    - TRANSLATEGEMMA_REPEAT_GUARD_MIN_GEN: min tokens before activation (default 32)
    """
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return None

    # TG-040: Get configurable repeat guard parameters
    window, min_gen = get_repeat_guard_params()

    class _RepeatTokenStop(StoppingCriteria):
        def __init__(self, prompt_len: int, window: int, min_gen: int):
            self.prompt_len = int(prompt_len)
            self.window = int(window)
            self.min_gen = int(min_gen)
            self.triggered = False  # TG-041: Track if guard fired

        def __call__(self, input_ids, scores, **kwargs):
            if input_ids is None or input_ids.numel() == 0:
                return False
            ids = input_ids[0] if input_ids.dim() == 2 else input_ids
            gen_len = int(ids.shape[0]) - self.prompt_len
            if gen_len < self.min_gen:
                return False
            if int(ids.shape[0]) < self.window:
                return False
            tail = ids[-self.window :]
            if bool((tail == tail[0]).all().item()):
                self.triggered = True
                return True
            return False

    if debug:
        print(f"[TranslateGemma] Degeneracy stop enabled (repeat-token guard, window={window}, min_gen={min_gen})")
    return StoppingCriteriaList([_RepeatTokenStop(prompt_len=prompt_len, window=window, min_gen=min_gen)])


def _build_end_of_turn_stopping_criteria(tokenizer, prompt_len: int, min_gen: int, debug: bool = False):
    """
    Stop on <end_of_turn>, but only after at least `min_gen` tokens are generated.

    This is used as a fallback when the model emits <end_of_turn> immediately
    (resulting in empty decoded outputs).
    """
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return None

    try:
        end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if end_of_turn_id is None or (unk_id is not None and int(end_of_turn_id) == int(unk_id)):
            return None
        end_of_turn_id = int(end_of_turn_id)
    except Exception:
        return None

    class _EndOfTurnMinGenStop(StoppingCriteria):
        def __init__(self, prompt_len: int, min_gen: int, end_of_turn_id: int):
            self.prompt_len = int(prompt_len)
            self.min_gen = int(min_gen)
            self.end_of_turn_id = int(end_of_turn_id)

        def __call__(self, input_ids, scores, **kwargs):
            if input_ids is None or input_ids.numel() == 0:
                return False
            ids = input_ids[0] if input_ids.dim() == 2 else input_ids
            gen_len = int(ids.shape[0]) - self.prompt_len
            if gen_len < self.min_gen:
                return False
            return bool(int(ids[-1].item()) == self.end_of_turn_id)

    if debug:
        print(f"[TranslateGemma] End-of-turn stop enabled (min_gen={int(min_gen)})")
    return StoppingCriteriaList(
        [_EndOfTurnMinGenStop(prompt_len=int(prompt_len), min_gen=int(min_gen), end_of_turn_id=end_of_turn_id)]
    )


def host_interrupt_types() -> tuple[type[BaseException], ...]:
    """Return the host's interrupt exception type, or nothing outside ComfyUI."""
    try:
        from comfy.model_management import InterruptProcessingException
    except Exception:
        return ()
    return (InterruptProcessingException,)


def _add_host_interrupt_stop(stopping_criteria: Any) -> Any:
    """Ask the host after every token whether the user pressed Cancel."""
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return stopping_criteria

    class _HostInterruptStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            # IMPORTANT: the host clears its flag when it raises, so whoever catches this
            # must pass it on; a swallowed interrupt cannot be seen again.
            throw_exception_if_processing_interrupted()
            return False

    criteria = StoppingCriteriaList() if stopping_criteria is None else stopping_criteria
    criteria.append(_HostInterruptStop())
    return criteria


def model_input_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return getattr(model, "device", "cpu")


def move_inputs(inputs: Any, input_device: Any, dtype: Any) -> dict[str, Any]:
    moved_inputs = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                moved_inputs[k] = v.to(input_device, dtype=dtype)
            else:
                moved_inputs[k] = v.to(input_device)
        else:
            moved_inputs[k] = v
    return moved_inputs


def resolve_input_budget(tokenizer: Any, request: TranslationRequest, *, image: bool = False) -> int:
    max_input_tokens = request.max_input_tokens
    effective_max_input_tokens = max_input_tokens
    if max_input_tokens == 0:
        context_limit = get_context_limit(tokenizer)
        reserved_for_output = request.max_new_tokens if request.max_new_tokens > 0 else 1024
        reserved_for_output = min(reserved_for_output, int(context_limit) - 1)
        available = int(context_limit) - reserved_for_output - 1
        if image:
            effective_max_input_tokens = min(max(available, IMAGE_MIN_INPUT_TOKENS), int(context_limit) - 1)
        else:
            effective_max_input_tokens = max(available, 64)
        if request.debug:
            label = "(image) max_input_tokens" if image else "max_input_tokens"
            result = "effective_max_input_tokens" if image else "resolved_max_input_tokens"
            print(
                f"[TranslateGemma] {label}=0 (Auto) -> "
                f"{result}={effective_max_input_tokens} "
                f"(context_limit={context_limit}, reserved_for_output={reserved_for_output})"
            )
    # Truncation can cut visual tokens, so the image path enforces a minimum even for Auto.
    if image and request.truncate_input and effective_max_input_tokens < IMAGE_MIN_INPUT_TOKENS:
        effective_max_input_tokens = IMAGE_MIN_INPUT_TOKENS
        if max_input_tokens != 0:
            print(
                "[TranslateGemma] WARNING: max_input_tokens is too low for image translation "
                f"({max_input_tokens}). Overriding to {effective_max_input_tokens} to avoid truncating visual tokens."
            )
    return effective_max_input_tokens


def generation_limits(
    tokenizer: Any, request: TranslationRequest, input_len: int, input_cap: int, *,
    image: bool = False, extracting: bool = False,
) -> tuple[int, dict[str, Any]]:
    requested = request.max_new_tokens
    if requested == 0:
        requested = _suggest_auto_max_new_tokens(tokenizer, input_len)
        if request.debug:
            label = "(image) max_new_tokens" if image else "max_new_tokens"
            print(f"[TranslateGemma] {label}=0 (Auto) -> requested_max_new_tokens={requested}")
    if extracting:
        requested = min(requested, IMAGE_EXTRACTION_MAX_TOKENS)
    limits = compute_effective_limits(
        tokenizer=tokenizer,
        input_len=input_len,
        max_new_tokens=requested,
        max_input_tokens=input_cap,
        strict_context_limit=request.strict_context_limit,
        truncate_input=request.truncate_input,
        debug=request.debug,
    )
    heuristic_cap = get_generation_heuristic_cap(input_len)
    before_heuristic = limits["effective_max_new_tokens"]
    limits["effective_max_new_tokens"] = min(before_heuristic, heuristic_cap)
    if request.debug and not image:
        if int(limits["effective_max_new_tokens"]) < before_heuristic:
            print(
                f"[TranslateGemma] Generation heuristic cap applied: "
                f"cap={heuristic_cap}, effective_max_new_tokens={before_heuristic}->{limits['effective_max_new_tokens']}"
            )
        else:
            print(
                f"[TranslateGemma] Generation heuristic cap: "
                f"cap={heuristic_cap}, effective_max_new_tokens={limits['effective_max_new_tokens']}"
            )
    return requested, limits


def assemble_generation_kwargs(
    inputs: dict[str, Any], tokenizer: Any, prompt_len: int, max_new_tokens: int, *,
    eot_relaxed_retry: bool, debug: bool,
) -> tuple[dict[str, Any], list[int] | None, Any]:
    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,  # TG-007: Explicit for performance
    )
    # If we previously observed "empty output" due to immediate <end_of_turn>,
    # retry once while *not* stopping on <end_of_turn> as an EOS token. Instead,
    # stop on <end_of_turn> only after a small minimum generation length.
    eos_ids = _get_generation_eos_token_ids(
        tokenizer,
        debug=debug,
        include_end_of_turn=(not eot_relaxed_retry),
    )
    if eos_ids:
        gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        gen_kwargs["pad_token_id"] = int(getattr(tokenizer, "eos_token_id", eos_ids[0]) or eos_ids[0])

    stopping_criteria = _build_degeneracy_stopping_criteria(
        prompt_len=prompt_len,
        debug=debug,
    )
    if eot_relaxed_retry:
        eot_criteria = _build_end_of_turn_stopping_criteria(
            tokenizer=tokenizer,
            prompt_len=prompt_len,
            min_gen=8,
            debug=debug,
        )
        if eot_criteria is not None:
            if stopping_criteria is None:
                stopping_criteria = eot_criteria
            else:
                stopping_criteria.extend(eot_criteria)
    stopping_criteria = _add_host_interrupt_stop(stopping_criteria)
    if stopping_criteria is not None:
        gen_kwargs["stopping_criteria"] = stopping_criteria
    return gen_kwargs, eos_ids, stopping_criteria


def generate_translation(
    model: Any, processor: Any, tokenizer: Any, inputs: dict[str, Any],
    max_new_tokens: int, *, eot_relaxed_retry: bool, debug: bool, image: bool = False,
) -> tuple[str, GenerationMeta]:
    with torch.inference_mode():
        prompt_len = int(inputs["input_ids"].shape[1])
        gen_kwargs, eos_ids, stopping_criteria = assemble_generation_kwargs(
            inputs, tokenizer, prompt_len, max_new_tokens,
            eot_relaxed_retry=eot_relaxed_retry, debug=debug,
        )
        t_gen_start = time.time()
        outputs = model.generate(**gen_kwargs)
        t_gen_elapsed = time.time() - t_gen_start

        end_of_turn_id = None
        try:
            end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if unk_id is not None and end_of_turn_id == unk_id:
                end_of_turn_id = None
        except Exception:
            pass

        gen_meta = infer_stop_reason(
            output_ids=outputs[0] if outputs is not None else None,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_ids or [],
            end_of_turn_id=end_of_turn_id,
            stopping_criteria=stopping_criteria,
        )

        if debug:
            label = "Image generation" if image else "Generation"
            print(f"[TranslateGemma] {label} time_s={t_gen_elapsed:.2f}")
        log_stop_reason(gen_meta, debug=debug)

    generated_ids = outputs[0][prompt_len:]
    if hasattr(processor, "decode"):
        translated_text = processor.decode(generated_ids, skip_special_tokens=True)
    else:
        translated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return translated_text, gen_meta
