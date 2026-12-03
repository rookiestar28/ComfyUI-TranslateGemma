"""Device selection and memory management for host and standalone runtimes."""

import gc
from contextlib import contextmanager, nullcontext

import torch


# TG-015: Host-aligned device override options.
DEVICE_OPTION_DEFAULT = "default"
DEVICE_OPTION_CPU = "cpu"
DEVICE_OPTION_PREFIX_GPU = "gpu:"
_FALLBACK_DEVICE_OPTIONS = (DEVICE_OPTION_DEFAULT, DEVICE_OPTION_CPU)


def _get_comfy_model_management():
    """Return ComfyUI model_management when available."""
    try:
        import comfy.model_management as model_management

        return model_management
    except Exception:
        return None


def _normalize_device_override(device_override: str | None) -> str:
    option = DEVICE_OPTION_DEFAULT if device_override is None else str(device_override).strip()
    if option in {"", "auto"}:
        return DEVICE_OPTION_DEFAULT
    return option


def _device_to_string(device) -> str:
    if device is None:
        return _legacy_default_device()
    return str(device)


def _legacy_default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _legacy_device_count() -> int:
    try:
        return int(torch.cuda.device_count())
    except Exception:
        return 1 if torch.cuda.is_available() else 0


def get_device_options() -> tuple[str, ...]:
    """Return host-aligned device override options for the node widget (TG-015)."""
    model_management = _get_comfy_model_management()
    option_helper = (
        getattr(model_management, "get_gpu_device_options", None)
        if model_management is not None
        else None
    )
    if callable(option_helper):
        try:
            options = list(option_helper())
            if DEVICE_OPTION_DEFAULT not in options:
                options.insert(0, DEVICE_OPTION_DEFAULT)
            if DEVICE_OPTION_CPU not in options:
                options.insert(1, DEVICE_OPTION_CPU)
            return tuple(str(option) for option in options)
        except Exception:
            pass

    options = [DEVICE_OPTION_DEFAULT, DEVICE_OPTION_CPU]
    if torch.cuda.is_available():
        count = _legacy_device_count()
        if count > 1:
            options.extend(f"{DEVICE_OPTION_PREFIX_GPU}{i}" for i in range(count))
    return tuple(options)


def _resolve_default_device(model_management) -> tuple[str, str]:
    default_helper = (
        getattr(model_management, "get_torch_device", None)
        if model_management is not None
        else None
    )
    if callable(default_helper):
        try:
            return _device_to_string(default_helper()), "comfy"
        except Exception:
            pass
    return _legacy_default_device(), "legacy"


def _device_override_warning(requested: str) -> str:
    if requested.startswith(DEVICE_OPTION_PREFIX_GPU):
        return "Unsupported device override: requested GPU device is unavailable; falling back to default."
    return "Unsupported device override; falling back to default."


def _parse_gpu_override_index(requested: str) -> int | None:
    if not requested.startswith(DEVICE_OPTION_PREFIX_GPU):
        return None
    raw_index = requested[len(DEVICE_OPTION_PREFIX_GPU):]
    if not raw_index.isascii() or not raw_index.isdecimal():
        return None
    try:
        return int(raw_index)
    except ValueError:
        return None


def _safe_device_option_label(requested: str) -> str:
    if requested in {DEVICE_OPTION_DEFAULT, DEVICE_OPTION_CPU}:
        return requested
    if requested.startswith(DEVICE_OPTION_PREFIX_GPU):
        gpu_index = _parse_gpu_override_index(requested)
        if gpu_index is not None:
            return f"{DEVICE_OPTION_PREFIX_GPU}{gpu_index}"
        return "gpu:invalid"
    return "unsupported"


def resolve_device_override(device_override: str | None = DEVICE_OPTION_DEFAULT) -> dict[str, str | None]:
    """
    Resolve a node device override to a concrete torch device string (TG-015).

    Returns a small dict to keep the public surface stable while still exposing
    enough context for cache keys, logs, tests, and error messages.
    """
    requested = _normalize_device_override(device_override)
    model_management = _get_comfy_model_management()

    if requested == DEVICE_OPTION_DEFAULT:
        device, source = _resolve_default_device(model_management)
        return {
            "requested": requested,
            "effective": DEVICE_OPTION_DEFAULT,
            "device": device,
            "cache_key": f"{DEVICE_OPTION_DEFAULT}:{device}",
            "source": source,
            "warning": None,
        }

    gpu_index = _parse_gpu_override_index(requested)

    is_supported_shape = requested == DEVICE_OPTION_CPU or gpu_index is not None
    resolver = (
        getattr(model_management, "resolve_gpu_device_option", None)
        if model_management is not None
        else None
    )
    if is_supported_shape and callable(resolver):
        try:
            resolved = resolver(requested)
        except Exception:
            resolved = None
        if resolved is not None:
            device = _device_to_string(resolved)
            return {
                "requested": requested,
                "effective": requested,
                "device": device,
                "cache_key": f"{requested}:{device}",
                "source": "comfy",
                "warning": None,
            }

    if requested == DEVICE_OPTION_CPU:
        device = "cpu"
        return {
            "requested": requested,
            "effective": requested,
            "device": device,
            "cache_key": f"{requested}:{device}",
            "source": "legacy",
            "warning": None,
        }

    # IMPORTANT: partial ComfyUI hosts may expose only get_torch_device(); keep
    # explicit GPU overrides independent from every optional host helper.
    if gpu_index is not None and torch.cuda.is_available():
        if gpu_index < _legacy_device_count():
            device = f"cuda:{gpu_index}"
            return {
                "requested": requested,
                "effective": requested,
                "device": device,
                "cache_key": f"{requested}:{device}",
                "source": "legacy",
                "warning": None,
            }

    default_device, source = _resolve_default_device(model_management)
    return {
        "requested": requested,
        "effective": DEVICE_OPTION_DEFAULT,
        "device": default_device,
        "cache_key": f"{DEVICE_OPTION_DEFAULT}:{default_device}",
        "source": source,
        "warning": _device_override_warning(requested),
    }


def get_device(device_override: str | None = DEVICE_OPTION_DEFAULT) -> str:
    """Determine the active device, optionally honoring a host-aligned override."""
    return str(resolve_device_override(device_override)["device"])


@contextmanager
def _legacy_cuda_device_context(device: str):
    previous = None
    if device.startswith("cuda:") and torch.cuda.is_available():
        try:
            requested = _parse_cuda_device_index(device)
            previous = torch.cuda.current_device()
            if previous != requested:
                torch.cuda.set_device(requested)
            else:
                previous = None
        except Exception:
            previous = None
    try:
        yield
    finally:
        if previous is not None:
            try:
                torch.cuda.set_device(previous)
            except Exception:
                pass


def get_cuda_device_context(device: str):
    """Return ComfyUI's CUDA device context when available, otherwise a local fallback."""
    if not str(device).startswith("cuda"):
        return nullcontext()

    model_management = _get_comfy_model_management()
    context_helper = (
        getattr(model_management, "cuda_device_context", None)
        if model_management is not None
        else None
    )
    if callable(context_helper):
        try:
            return context_helper(torch.device(device))
        except Exception:
            pass
    return _legacy_cuda_device_context(str(device))


def _build_model_device_map(device: str, effective_device_option: str):
    if not str(device).startswith("cuda"):
        return None
    if effective_device_option == DEVICE_OPTION_DEFAULT:
        return "auto"
    return {"": str(device)}


def cuda_supports_bf16(device_index: int = None) -> bool:
    """
    Check if CUDA device supports BF16 (bfloat16).

    Args:
        device_index: CUDA device index to check. If None, uses current device.

    Detection strategy:
    - Uses torch.cuda.get_device_capability(device_index) for multi-GPU accuracy
    - Ampere (SM 8.0) and newer support BF16

    Returns:
        True if BF16 is supported, False otherwise
    """
    if not torch.cuda.is_available():
        return False

    try:
        if device_index is None:
            device_index = torch.cuda.current_device()
        major, _ = torch.cuda.get_device_capability(device_index)
        return major >= 8
    except Exception:
        return False


def _parse_cuda_device_index(device: str) -> int:
    """Parse CUDA device index from device string."""
    if ":" in device:
        try:
            return int(device.split(":")[1])
        except (ValueError, IndexError):
            return 0
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


def get_torch_dtype(device: str) -> torch.dtype:
    """
    Determine the optimal torch dtype for the given device.

    Returns:
        - cuda: bfloat16 if supported, else float16
        - mps/cpu: float32 (conservative, stable)
    """
    if device.startswith("cuda"):
        device_index = _parse_cuda_device_index(device)
        if cuda_supports_bf16(device_index):
            return torch.bfloat16
        else:
            return torch.float16
    else:
        return torch.float32


def cleanup_torch_memory():
    """
    Clean up GPU/CPU memory after model unload (TG-004).

    Performs:
    - Python garbage collection
    - CUDA cache clearing (if available)
    - CUDA IPC collection (if available)
    """
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
