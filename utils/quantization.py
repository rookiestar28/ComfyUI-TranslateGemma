"""Optional BitsAndBytes quantization and dependency checks."""

import os

import torch

from .device_policy import cuda_supports_bf16


# TG-014: Valid quantization options
QUANTIZATION_OPTIONS = ("none", "bnb-8bit", "bnb-4bit")


def _get_bnb_compute_dtype() -> torch.dtype:
    """
    Get compute dtype for BitsAndBytes 4-bit quantization (TG-014).

    Priority:
    1. TRANSLATEGEMMA_BNB_4BIT_COMPUTE_DTYPE env var (bf16 or fp16)
    2. Auto-detect: BF16 if CUDA supports it, else FP16
    """
    env_dtype = os.environ.get("TRANSLATEGEMMA_BNB_4BIT_COMPUTE_DTYPE", "").strip().lower()
    if env_dtype == "bf16":
        return torch.bfloat16
    elif env_dtype == "fp16":
        return torch.float16
    # Auto-detect
    if cuda_supports_bf16():
        return torch.bfloat16
    return torch.float16


def _get_bnb_double_quant() -> bool:
    """
    Get double quantization setting for BitsAndBytes 4-bit (TG-014).

    Default: True (enabled)
    Env override: TRANSLATEGEMMA_BNB_4BIT_DOUBLE_QUANT=0 to disable
    """
    env_val = os.environ.get("TRANSLATEGEMMA_BNB_4BIT_DOUBLE_QUANT", "").strip()
    if env_val == "0":
        return False
    return True


def _check_bnb_availability(quantization: str, device: str) -> None:
    """
    Check if bitsandbytes quantization is available (TG-014).

    Raises RuntimeError with actionable message if:
    - Device is not CUDA
    - bitsandbytes is not installed
    - BitsAndBytesConfig is not available in transformers
    """
    if quantization == "none":
        return

    # This project keeps a narrower policy than upstream BnB until each host backend is tested.
    if not device.startswith("cuda"):
        raise RuntimeError(
            f"TranslateGemma bitsandbytes mode (quantization={quantization}) is currently enabled "
            "only for this project's CUDA device path.\n\n"
            "To resolve:\n"
            "- Select a CUDA device supported by the active ComfyUI environment, OR\n"
            "- Set quantization=none to use the host's normal model-loading path\n"
            "Official upstream backend availability does not imply project-level support."
        )

    # IMPORTANT: keep this import inside the BnB-only branch and redact every
    # native-loader failure; these errors often expose local library paths.
    try:
        import bitsandbytes  # noqa: F401
    except Exception:
        raise RuntimeError(
            f"bitsandbytes quantization (quantization={quantization}) requires bitsandbytes to be installed.\n\n"
            "To resolve:\n"
            "- In ComfyUI's Python environment, run: python -m pip install -r requirements-quantization.txt\n"
            "- Or run: python -m pip install \"bitsandbytes>=0.49.2\"\n"
            "- Official instructions: https://huggingface.co/docs/bitsandbytes/installation\n"
            "- Or set quantization=none to use the host's normal model-loading path\n\n"
            "Do not replace ComfyUI's PyTorch build as part of this optional install."
        ) from None

    # 3. Check BitsAndBytesConfig in transformers
    try:
        from transformers import BitsAndBytesConfig  # noqa: F401
    except ImportError:
        raise RuntimeError(
            f"bitsandbytes quantization (quantization={quantization}) requires BitsAndBytesConfig from transformers.\n"
            "To resolve in ComfyUI's Python environment:\n"
            "- Reinstall this node's declared requirements without replacing the host's PyTorch build\n"
            "- Or set quantization=none to use the host's normal model-loading path\n"
            "- Integration guide: https://huggingface.co/docs/transformers/main/quantization/bitsandbytes"
        ) from None


def _build_quantization_config(quantization: str):
    """
    Build BitsAndBytesConfig for the requested quantization mode (TG-014).

    Args:
        quantization: One of "none", "bnb-8bit", "bnb-4bit"

    Returns:
        BitsAndBytesConfig or None (for quantization="none")
    """
    if quantization == "none":
        return None

    from transformers import BitsAndBytesConfig

    if quantization == "bnb-8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "bnb-4bit":
        compute_dtype = _get_bnb_compute_dtype()
        use_double_quant = _get_bnb_double_quant()
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        raise ValueError(f"Invalid quantization mode: {quantization}. Choose from: {QUANTIZATION_OPTIONS}")
