import os
from contextlib import ExitStack
from typing import Any, Callable

import torch

from .debug_utils import redact_path
from .image_preprocess import cleanup_temp_image, preprocess_for_translategemma, save_preprocessed_image
from .node_inputs import TranslationRequest
from .runtime_constants import VISION_TARGET_SIZE


# TG-043: an extract-only sentence for image passes whose target is their source language.
# The default stays off unless the real-weight measurement meets the fixed limits.
_EXTRACT_SWITCH = "TRANSLATEGEMMA_IMAGE_EXTRACT_INSTRUCTION"
_EXTRACT_DEFAULT_ON = False
_EXTRACT_INSTRUCTION = (
    "Copy the text exactly as it appears and keep its line breaks. "
    "Do not translate, correct, complete or explain it. Output only the text."
)
_IMAGE_MARKER = "<start_of_image>"


def comfy_image_to_pil(image: Any):
    import numpy as np
    from PIL import Image

    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image)

    # ComfyUI IMAGE is typically [B,H,W,C]
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    if arr.shape[-1] == 4:
        arr = arr[..., :3]

    # Normalize to uint8 RGB
    if arr.dtype != np.uint8:
        max_val = float(arr.max()) if arr.size else 1.0
        if max_val <= 1.5:
            arr = (arr.clip(0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr = arr.clip(0.0, 255.0).astype(np.uint8)

    return Image.fromarray(arr, mode="RGB")


def image_resize_mode(request: TranslationRequest) -> str:
    image_resize_mode = request.image_resize_mode
    resize_mode = (image_resize_mode or "letterbox").strip().lower()
    if resize_mode not in {"letterbox", "processor", "stretch"}:
        print(f"[TranslateGemma] WARNING: Invalid image_resize_mode='{image_resize_mode}', using 'letterbox'")
        resize_mode = "letterbox"
    return resize_mode


def preprocess_image(pil_image: Any, request: TranslationRequest, resize_mode: str) -> Any:
    image_enhance, debug = request.image_enhance, request.debug
    return preprocess_for_translategemma(
        pil_image=pil_image,
        target_size=VISION_TARGET_SIZE,
        enhance=image_enhance,
        debug=debug,
        resize_mode=resize_mode,
    )


def log_image_runtime(device: str, input_device: Any, t_load_s: float, get_device: Callable) -> None:
    cuda_available = torch.cuda.is_available()
    cuda_name = None
    if cuda_available:
        try:
            cuda_name = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception:
            cuda_name = "unknown"
    print(
        "[TranslateGemma] Image runtime info: "
        f"cuda_available={cuda_available}, cuda_device={cuda_name}, "
        f"device_override={device}, resolved_device={get_device(device)}, "
        f"model_input_device={input_device}, load_time_s={t_load_s:.2f}"
    )


def image_inference_context(
    request: TranslationRequest, repo_id: str, resolved_device: Any, dtype: Any, cache_dir: str,
    effective_max_input_tokens: int, source_code: str, target_code: str, target_code_for_image: str,
) -> str:
    return (
        f"mode: image | model_size: {request.model_size} | repo_id: {repo_id} | "
        f"device_override: {request.device} | resolved_device: {resolved_device} | "
        f"dtype: {dtype} | cache_dir: {cache_dir} | "
        f"user_max_new_tokens: {request.max_new_tokens} | max_input_tokens: {request.max_input_tokens} | "
        f"effective_max_input_tokens: {effective_max_input_tokens} | "
        f"truncate: {request.truncate_input} | strict_limit: {request.strict_context_limit} | "
        f"source_lang_code: {source_code} | target_lang_code: {target_code} | "
        f"image_target_lang_code: {target_code_for_image} | "
        f"image_enhance: {request.image_enhance} | image_two_pass: {request.image_two_pass}"
    )


def _image_messages(source_code: str, target_code: str, **attachment: Any) -> list[dict[str, Any]]:
    return [{"role": "user", "content": [{
        "type": "image", "source_lang_code": source_code, "target_lang_code": target_code, **attachment,
    }]}]


def _extract_instruction_enabled() -> bool:
    return {"1": True, "0": False}.get(os.environ.get(_EXTRACT_SWITCH, "").strip(), _EXTRACT_DEFAULT_ON)


def _prepare_extraction_inputs(
    processor: Any, image: Any, source_code: str, truncation: dict[str, Any], debug: bool,
) -> Any:
    """Tokenize the official prompt with the extract-only sentence, or return None.

    The template accepts one content item and ignores extra text on an image item, so the
    rendered prompt is edited instead.
    """
    try:
        prompt = processor.apply_chat_template(
            _image_messages(source_code, source_code), tokenize=False, add_generation_prompt=True,
        )
        head, marker, tail = prompt.partition(_IMAGE_MARKER)
        body = head.rstrip("\n")
        if not marker or _IMAGE_MARKER in tail or body == head:
            raise ValueError("unexpected image prompt layout")
        addition = f" {_EXTRACT_INSTRUCTION}" if _EXTRACT_INSTRUCTION else ""
        # IMPORTANT: the rendered template already starts with BOS; adding special tokens
        # here would send it twice.
        inputs = processor(
            text=body + addition + head[len(body):] + marker + tail, images=[image],
            add_special_tokens=False, return_tensors="pt", **truncation,
        )
    except Exception as error:
        if debug:
            print(f"[TranslateGemma] Extraction prompt unavailable ({type(error).__name__}); using the standard prompt")
        return None
    if debug:
        print("[TranslateGemma] Image input mode: extract-prompt")
    return inputs


def prepare_image_inputs(
    processor: Any, preprocessed_image: Any, request: TranslationRequest,
    source_code: str, target_code_for_image: str, effective_max_input_tokens: int,
    repo_id: str, cache_dir: str, image_files: ExitStack,
) -> Any:
    model_size, truncate_input, debug = request.model_size, request.truncate_input, request.debug
    # TG-030: Check multimodal capability before attempting
    if not hasattr(processor, "apply_chat_template"):
        raise RuntimeError(
            f"Image translation requires processor.apply_chat_template, which is missing.\n\n"
            f"This usually means your transformers version is too old.\n"
            f"Recommended: transformers>=4.57\n\n"
            f"[Context] model_size={model_size}, repo_id={repo_id}, cache_dir={cache_dir}"
        )

    kwargs = dict(
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    if truncate_input:
        kwargs["truncation"] = True
        kwargs["max_length"] = int(effective_max_input_tokens)

    if source_code == target_code_for_image and _extract_instruction_enabled():
        truncation = {key: kwargs[key] for key in ("truncation", "max_length") if key in kwargs}
        extracted = _prepare_extraction_inputs(
            processor, preprocessed_image, source_code, truncation, debug,
        )
        if extracted is not None:
            return extracted

    inputs = None
    used_image_path = None

    # Best-effort: try an in-memory image path first to avoid temp-file I/O.
    try:
        import inspect

        try:
            sig = inspect.signature(processor.apply_chat_template)
        except Exception:
            sig = None

        if sig is not None and "images" in sig.parameters:
            messages_mem = _image_messages(source_code, target_code_for_image)
            try:
                inputs = processor.apply_chat_template(messages_mem, images=[preprocessed_image], **kwargs)
                used_image_path = "in-memory(images=...)"
            except Exception:
                inputs = None

        if inputs is None:
            messages_mem_inline = _image_messages(source_code, target_code_for_image, image=preprocessed_image)
            try:
                inputs = processor.apply_chat_template(messages_mem_inline, **kwargs)
                used_image_path = "in-message(image=...)"
            except Exception:
                inputs = None
    except Exception:
        inputs = None

    if inputs is None:
        # TG-025: url-only path (matches official examples; slower due to disk I/O)
        tmp_path = save_preprocessed_image(
            pil_image=preprocessed_image,
            keep_file=debug,  # Keep file for inspection if debug mode
            debug=debug,
        )
        # Keep the file through any nested retry or pass two, then clean up before model unload.
        if tmp_path:
            image_files.callback(cleanup_temp_image, tmp_path, keep_for_debug=debug)

        messages_url = _image_messages(source_code, target_code_for_image, url=tmp_path)

        if debug:
            print(f"[TranslateGemma] Image path: {redact_path(tmp_path)} (url-only structured)")

        # TG-030: Wrap apply_chat_template with targeted error handling
        try:
            inputs = processor.apply_chat_template(messages_url, **kwargs)
            used_image_path = "url-only(file)"
        except Exception as template_err:
            raise RuntimeError(
                f"processor.apply_chat_template failed for image translation.\n\n"
                f"Error: {type(template_err).__name__}: {template_err}\n\n"
                f"Possible causes:\n"
                f"- Invalid language codes (source='{source_code}', target='{target_code_for_image}')\n"
                f"- Incompatible transformers/processor version\n"
                f"- Corrupted image or temp file\n\n"
                f"To debug, enable: debug=true + TRANSLATEGEMMA_VERBOSE_DEBUG=1\n"
                f"[Context] model_size={model_size}, repo_id={repo_id}"
            ) from template_err
    elif debug:
        print(f"[TranslateGemma] Image input mode: {used_image_path}")
    return inputs
