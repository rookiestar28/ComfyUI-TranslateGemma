"""TranslateGemma model loader facade and single-model cache owner."""

import os
import threading
from functools import wraps
from typing import Callable, NoReturn, Optional, ParamSpec, TypeVar

import torch

from .device_policy import (
    DEVICE_OPTION_CPU,
    DEVICE_OPTION_DEFAULT,
    DEVICE_OPTION_PREFIX_GPU,
    _build_model_device_map,
    _get_comfy_model_management,
    _legacy_cuda_device_context,
    _parse_cuda_device_index,
    _safe_device_option_label,
    cleanup_torch_memory,
    cuda_supports_bf16,
    get_cuda_device_context,
    get_device,
    get_device_options,
    get_torch_dtype,
    resolve_device_override,
)
from .hf_load_policy import (
    _SafeModelLoadError,
    _detect_auth_error,
    _import_auto_classes,
    _is_remote_code_allowed,
    _is_unsafe_weights_allowed,
    _load_pretrained_with_security_policy,
    _raise_auth_error,
)
from .model_storage import (
    _get_model_base_candidates,
    _get_registered_llm_roots,
    _is_snapshot_complete,
    _weight_index_missing_entries,
    ensure_model_downloaded,
    get_model_dir,
    get_model_path,
)
from .quantization import (
    QUANTIZATION_OPTIONS,
    _build_quantization_config,
    _check_bnb_availability,
    _get_bnb_compute_dtype,
    _get_bnb_double_quant,
)

# Model repository mapping
MODEL_REPOS = {
    "4B": "google/translategemma-4b-it",
    "12B": "google/translategemma-12b-it",
    "27B": "google/translategemma-27b-it",
}

# TG-029: Thread-safety lock for cache operations
_MODEL_CACHE_LOCK = threading.RLock()

# Unset until the first model load; a class installed by a caller is kept.
AutoProcessor = AutoModelForImageTextToText = None

_P = ParamSpec("_P")
_R = TypeVar("_R")


def serialized_model_access(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Serialize a complete model-cache ownership interval."""

    @wraps(function)
    def synchronized(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        # CRITICAL: keep load through inference/unload under this RLock; narrowing
        # the interval permits duplicate residency or unload during active inference.
        with _MODEL_CACHE_LOCK:
            return function(*args, **kwargs)

    return synchronized

# Single-model cache (TG-004: only one model in memory at a time)
# TG-014: Cache key now includes quantization and revision for correct reload
_current_model: Optional[tuple] = None  # (model, processor_or_tokenizer)
_current_model_key: Optional[tuple[str, str, Optional[str], str]] = None  # (model_size, quantization, revision, device_key)


def unload_current_model():
    """
    Unload the currently loaded model and free memory (TG-004).

    This ensures only one model is in memory at a time.
    TG-029: Thread-safe with _MODEL_CACHE_LOCK.
    TG-014: Now uses _current_model_key tuple instead of _current_model_size.
    """
    global _current_model, _current_model_key

    with _MODEL_CACHE_LOCK:
        if _current_model is not None:
            model, processor_or_tokenizer = _current_model
            model_key = _current_model_key

            # Clear references
            _current_model = None
            _current_model_key = None
            del model
            del processor_or_tokenizer

            # Clean up memory
            cleanup_torch_memory()

            if model_key:
                model_size = model_key[0]
                quantization = model_key[1] if len(model_key) > 1 else "none"
                device_key = model_key[3] if len(model_key) > 3 else "unknown"
                print(
                    f"[TranslateGemma] {model_size} model "
                    f"(quantization={quantization}, device={device_key}) unloaded, memory cleaned"
                )
            else:
                print("[TranslateGemma] Model unloaded, memory cleaned")


def _build_load_context(
    model_size: str,
    repo_id: str,
    device: str,
    dtype,
    revision: str = None,
    device_override: str = DEVICE_OPTION_DEFAULT,
    effective_device_option: str = DEVICE_OPTION_DEFAULT,
) -> str:
    """
    Build context string for error messages (TG-008).

    Provides key information for debugging load/inference failures.
    """
    lines = [
        f"model_size: {model_size}",
        f"repo_id: {repo_id}",
        f"device: {device}",
        f"dtype: {dtype}",
        f"device_override: {device_override}",
        f"effective_device_option: {effective_device_option}",
    ]
    if revision:
        lines.append("revision: configured")
    return " | ".join(lines)


def _reuse_or_release_cached_model(
    model_size: str,
    quantization: str,
    resolved_device: str,
    resolved_device_key: str,
    model_key: tuple[str, str, Optional[str], str],
) -> tuple | None:
    # TG-029: Thread-safe cache check and switch
    with _MODEL_CACHE_LOCK:
        # Return cached model if same key is requested (TG-014: includes quantization)
        if _current_model is not None and _current_model_key == model_key:
            print(
                f"[TranslateGemma] Using cached {model_size} model "
                f"(quantization={quantization}, device={resolved_device})"
            )
            return _current_model

        # Unload current model before loading new one (single-model cache)
        if _current_model is not None:
            old_size = _current_model_key[0] if _current_model_key else "unknown"
            old_quant = _current_model_key[1] if _current_model_key and len(_current_model_key) > 1 else "none"
            old_device = _current_model_key[3] if _current_model_key and len(_current_model_key) > 3 else "unknown"
            print(
                f"[TranslateGemma] Switching from {old_size} "
                f"(quantization={old_quant}, device={old_device}) to {model_size} "
                f"(quantization={quantization}, device={resolved_device_key})"
            )
        unload_current_model()
    return None


def _prepare_load_source(repo_id: str, cache_dir: str, revision: Optional[str]) -> tuple[str, bool]:
    global AutoProcessor, AutoModelForImageTextToText
    if AutoProcessor is None or AutoModelForImageTextToText is None:
        processor_class, model_class = _import_auto_classes()
        AutoProcessor = processor_class if AutoProcessor is None else AutoProcessor
        AutoModelForImageTextToText = model_class if AutoModelForImageTextToText is None else AutoModelForImageTextToText
    if AutoProcessor is None or AutoModelForImageTextToText is None:
        raise _SafeModelLoadError(
            "TranslateGemma (Gemma 3) requires a newer transformers build that provides "
            "`AutoProcessor` and `AutoModelForImageTextToText` (recommended: transformers>=4.57)."
        )

    # TG-016: Explicit download before loading (Windows-friendly, skip if present)
    ensure_model_downloaded(repo_id, cache_dir, revision)

    # BUGFIX (manual/offline snapshot loading):
    # `cache_dir` in from_pretrained(...) is only a cache root hint; it does NOT
    # mean "load directly from this folder". If we pass `repo_id`, transformers
    # may still resolve through HF endpoints (e.g. HF_ENDPOINT mirrors), which
    # breaks users who manually copied a complete snapshot for offline use.
    #
    # When the local snapshot folder is complete, load from the local path itself
    # and force local_files_only=True so no network lookup is attempted.
    snapshot_complete, _ = _is_snapshot_complete(cache_dir, debug=False)
    load_source = cache_dir if snapshot_complete else repo_id
    local_files_only = bool(snapshot_complete)
    if snapshot_complete:
        print("[TranslateGemma] Using complete local snapshot (local_files_only=True)")
    else:
        print(f"[TranslateGemma] Local snapshot incomplete; loading via repo id: {repo_id}")
    return load_source, local_files_only


def _load_processor(
    repo_id: str, cache_dir: str, revision: Optional[str], load_source: str, local_files_only: bool
) -> object:
    return _load_pretrained_with_security_policy(
        AutoProcessor,
        load_source,
        {
            "cache_dir": cache_dir,
            "revision": revision,
            "local_files_only": local_files_only,
            "trust_remote_code": False,
        },
        repo_id=repo_id,
        revision=revision,
        stage="processor",
        allow_weight_fallback=False,
    )


def _model_load_kwargs(
    cache_dir: str,
    revision: Optional[str],
    local_files_only: bool,
    dtype: torch.dtype,
    device: str,
    effective_device_option: str,
    quantization: str,
) -> dict[str, object]:
    # TG-014: Build quantization config
    quantization_config = _build_quantization_config(quantization)
    if quantization_config:
        compute_dtype = _get_bnb_compute_dtype()
        print(f"[TranslateGemma] Using BitsAndBytes quantization: {quantization}, compute_dtype={compute_dtype}")

    # TG-017 + TG-026: Prefer safetensors, apply remote-code policy
    # TG-014: Add quantization_config when using bitsandbytes
    model_kwargs = dict(
        cache_dir=cache_dir,
        revision=revision,
        local_files_only=local_files_only,
        torch_dtype=dtype,
        device_map=_build_model_device_map(device, effective_device_option),
        trust_remote_code=False,
        use_safetensors=True,
    )
    if quantization_config:
        model_kwargs["quantization_config"] = quantization_config
    return model_kwargs


def _raise_load_failure(
    e: Exception, model_size: str, repo_id: str, device: str, dtype: torch.dtype, revision: Optional[str],
    *, requested_device_label: str, effective_device_option: str, quantization: str,
) -> NoReturn:
    # IMPORTANT: accept only the sanitized device label. A saved workflow can carry an
    # arbitrary device string, and this context is shown to the user.
    # TG-004: Detect gated/auth errors and provide actionable guidance
    if _detect_auth_error(e):
        _raise_auth_error(repo_id)

    # TG-008: Include context in error message
    context = _build_load_context(
        model_size,
        repo_id,
        device,
        dtype,
        revision,
        device_override=requested_device_label,
        effective_device_option=effective_device_option,
    )
    context += f" | quantization: {quantization}"
    raise _SafeModelLoadError(
        "Failed to load TranslateGemma. Check model access, local storage, dependency "
        f"compatibility, and device configuration.\n[Context] {context}"
    ) from None


@serialized_model_access
def load_model(
    model_size: str,
    revision: Optional[str] = None,
    quantization: str = "none",
    device_override: str = DEVICE_OPTION_DEFAULT,
) -> tuple:
    """
    Load TranslateGemma model and tokenizer with single-model cache (TG-004).

    Args:
        model_size: One of "4B", "12B", "27B"
        revision: Optional HuggingFace revision/commit hash for reproducibility (TG-006)
        quantization: Quantization mode (TG-014): "none", "bnb-8bit", or "bnb-4bit"
        device_override: Device override (TG-015): "default", "cpu", or "gpu:N"

    Returns:
        Tuple of (model, processor)
    """
    global _current_model, _current_model_key

    # Validate quantization option
    if quantization not in QUANTIZATION_OPTIONS:
        raise ValueError(f"Invalid quantization mode: {quantization}. Choose from: {QUANTIZATION_OPTIONS}")

    device_selection = resolve_device_override(device_override)
    resolved_device = str(device_selection["device"])
    resolved_device_key = str(device_selection["cache_key"])
    effective_device_option = str(device_selection["effective"])
    requested_device_option = str(device_selection["requested"])
    requested_device_label = _safe_device_option_label(requested_device_option)

    # Check env var for revision override
    env_revision = os.environ.get("TRANSLATEGEMMA_REVISION")
    if env_revision and not revision:
        revision = env_revision

    # TG-015: Include device in the cache key so CPU/GPU override switches cannot reuse
    # a model loaded on the wrong device.
    model_key = (model_size, quantization, revision, resolved_device_key)

    cached_model = _reuse_or_release_cached_model(model_size, quantization, resolved_device, resolved_device_key, model_key)
    if cached_model is not None:
        return cached_model

    repo_id = MODEL_REPOS.get(model_size)
    if not repo_id:
        raise ValueError(f"Invalid model size: {model_size}. Choose from: {list(MODEL_REPOS.keys())}")

    device = resolved_device
    cache_dir = get_model_path(repo_id)  # TG-005: isolated per repo
    dtype = get_torch_dtype(device)

    print(f"[TranslateGemma] Loading {model_size} model from {repo_id}...")
    if device_selection.get("warning"):
        print(f"[TranslateGemma] WARNING: {device_selection['warning']}")
    print(
        f"[TranslateGemma] Device: {device}, dtype: {dtype}, quantization: {quantization}, "
        f"device_override={requested_device_label}, effective_device={effective_device_option}"
    )
    print("[TranslateGemma] Cache dir: [configured model cache]")
    if revision:
        print("[TranslateGemma] Revision: [configured]")

    # TG-014: Check bitsandbytes availability before loading
    _check_bnb_availability(quantization, device)

    processor = None
    model = None
    try:
        load_source, local_files_only = _prepare_load_source(repo_id, cache_dir, revision)

        processor = _load_processor(repo_id, cache_dir, revision, load_source, local_files_only)

        model_kwargs = _model_load_kwargs(
            cache_dir, revision, local_files_only, dtype, device, effective_device_option, quantization
        )

        with get_cuda_device_context(device):
            model = _load_pretrained_with_security_policy(
                AutoModelForImageTextToText,
                load_source,
                model_kwargs,
                repo_id=repo_id,
                revision=revision,
                stage="model",
                allow_weight_fallback=True,
            )

        # TG-014: Do not call model.to(device) for quantized models (already device-mapped)
        if not device.startswith("cuda") and quantization == "none":
            model = model.to(device)

        # TG-007: Set model to eval mode for inference
        model.eval()

        # TG-014: Store full model key including quantization. The lifecycle
        # decorator retains exclusive ownership through this publication.
        _current_model = (model, processor)
        _current_model_key = model_key

        print(
            f"[TranslateGemma] {model_size} model loaded successfully on {device} "
            f"(eval mode, quantization={quantization}, device_override={requested_device_label})"
        )
        return model, processor

    except Exception as e:
        # Drop partial objects before allocator cleanup so collection is effective.
        model = None
        processor = None
        cleanup_torch_memory()

        if isinstance(e, _SafeModelLoadError):
            raise

        _raise_load_failure(
            e, model_size, repo_id, device, dtype, revision, requested_device_label=requested_device_label,
            effective_device_option=effective_device_option, quantization=quantization,
        )


def unload_model(model_size: str = None):
    """
    Unload model from memory (backward compatible API).

    Args:
        model_size: Ignored for single-model cache; unloads current model
    """
    unload_current_model()


def get_available_models() -> list[str]:
    """Return list of available model sizes."""
    return list(MODEL_REPOS.keys())


def get_current_model_size() -> Optional[str]:
    """Return the currently loaded model size, or None if no model is loaded."""
    with _MODEL_CACHE_LOCK:
        if _current_model_key is None:
            return None
        return _current_model_key[0]


def get_current_quantization() -> Optional[str]:
    """Return the currently loaded model's quantization mode, or None if no model is loaded (TG-014)."""
    with _MODEL_CACHE_LOCK:
        if _current_model_key is None:
            return None
        return _current_model_key[1] if len(_current_model_key) > 1 else "none"


def is_model_loaded() -> bool:
    """Check if a model is currently loaded."""
    with _MODEL_CACHE_LOCK:
        return _current_model is not None
