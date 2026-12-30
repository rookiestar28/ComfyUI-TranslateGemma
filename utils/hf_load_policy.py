"""Hugging Face model-load policy and safe error reporting."""

import os
from typing import Any, NoReturn, Optional


_TRUE_POLICY_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_POLICY_VALUES = frozenset({"", "0", "false", "no", "off"})


class _SafeModelLoadError(RuntimeError):
    """A user-facing load failure whose message is safe to expose."""


def _read_explicit_opt_in(name: str) -> tuple[bool, str]:
    """Read a boolean security policy without echoing its potentially sensitive value."""
    raw_value = os.environ.get(name)
    normalized = "" if raw_value is None else raw_value.strip().lower()
    if normalized in _TRUE_POLICY_VALUES:
        return True, f"{name}=enabled"
    if normalized in _FALSE_POLICY_VALUES:
        return False, f"{name}=disabled"
    return False, f"{name}=invalid (expected 0/1, false/true, no/yes, or off/on)"


def _is_remote_code_allowed(repo_id: Optional[str] = None) -> tuple[bool, str]:
    """
    Check if remote code execution is allowed based on policy (TG-026).

    Environment variables:
    - TRANSLATEGEMMA_ALLOW_REMOTE_CODE: explicit boolean opt-in (default: deny)
    - TRANSLATEGEMMA_REMOTE_CODE_ALLOWLIST: comma-separated repo IDs (optional)

    Precedence:
    1) Missing, false, or malformed opt-in → deny
    2) If allowlist is set → require an exact repo_id match
    3) Otherwise → allow because the explicit opt-in is present

    Returns:
        Tuple of (is_allowed, reason_string)
    """
    allowed, reason = _read_explicit_opt_in("TRANSLATEGEMMA_ALLOW_REMOTE_CODE")
    if not allowed:
        return False, reason

    allowlist_env = os.environ.get("TRANSLATEGEMMA_REMOTE_CODE_ALLOWLIST", "").strip()
    if allowlist_env:
        allowed_repos = {entry.strip() for entry in allowlist_env.split(",") if entry.strip()}
        if repo_id is None or repo_id not in allowed_repos:
            return False, "repository is not in TRANSLATEGEMMA_REMOTE_CODE_ALLOWLIST"
        return True, "explicit opt-in and exact allowlist match"

    return True, "explicit opt-in"


def _is_unsafe_weights_allowed() -> tuple[bool, str]:
    """Return the independent opt-in state for non-safetensors model weights."""
    return _read_explicit_opt_in("TRANSLATEGEMMA_ALLOW_UNSAFE_WEIGHTS")


def _is_remote_code_required_error(error: Exception) -> bool:
    """Classify only errors that explicitly request repository code execution."""
    message = str(error).casefold()
    if "trust_remote_code" not in message:
        return False
    return any(
        marker in message
        for marker in (
            "requires custom",
            "requires you to execute",
            "custom repository code",
            "contains custom code",
            "must be executed",
            "must execute",
            "execute the configuration file",
        )
    )


def _is_safetensors_unavailable_error(error: Exception) -> bool:
    """Classify absence of safetensors without treating corruption as format absence."""
    message = str(error).casefold()
    if "safetensor" not in message:
        return False
    return any(
        marker in message
        for marker in (
            "no safetensor",
            "safetensors not available",
            "safetensors weights were not found",
            "does not appear to have a file named",
            "does not contain safetensor",
        )
    )


def _raise_safe_stage_failure(stage: str, error: Exception) -> NoReturn:
    if _detect_auth_error(error):
        raise _SafeModelLoadError(
            f"TranslateGemma {stage} loading failed due to authentication or repository access. "
            "Verify model access and Hugging Face authentication."
        ) from None
    raise _SafeModelLoadError(
        f"TranslateGemma {stage} loading failed. Check network access, disk space, "
        "model files, and Transformers compatibility."
    ) from None


def _import_auto_classes() -> tuple[Any, Any]:
    """Return the two Auto classes, or (None, None) when transformers cannot provide them."""
    # IMPORTANT: keep this import inside the function. ComfyUI no longer imports transformers at
    # startup, so a module-level import slows every host start and can stop the node from registering.
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except Exception:
        return None, None
    return AutoProcessor, AutoModelForImageTextToText


def _load_pretrained_with_security_policy(
    loader: Any,
    load_source: str,
    load_kwargs: dict[str, Any],
    *,
    repo_id: str,
    revision: Optional[str],
    stage: str,
    allow_weight_fallback: bool,
) -> Any:
    """Load with explicit, independently authorized permission transitions."""
    kwargs = dict(load_kwargs)
    attempted_states = set()

    while True:
        state = (
            bool(kwargs.get("trust_remote_code", False)),
            kwargs.get("use_safetensors"),
        )
        if state in attempted_states:
            raise _SafeModelLoadError(
                f"TranslateGemma {stage} loading stopped after a repeated security-policy state."
            )
        attempted_states.add(state)

        try:
            return loader.from_pretrained(load_source, **kwargs)
        except Exception as load_error:
            # CRITICAL: generic load failures must never authorize executable repository code.
            if (
                not kwargs.get("trust_remote_code", False)
                and _is_remote_code_required_error(load_error)
            ):
                remote_allowed, policy_reason = _is_remote_code_allowed(repo_id)
                if not remote_allowed:
                    raise _SafeModelLoadError(
                        f"TranslateGemma {stage} loading requires repository custom code, but "
                        f"remote code is denied ({policy_reason}). Set "
                        "TRANSLATEGEMMA_ALLOW_REMOTE_CODE=1 and optionally configure the exact "
                        "repository allowlist."
                    ) from None
                kwargs["trust_remote_code"] = True
                print(
                    f"[TranslateGemma] Loading {stage} with trust_remote_code=True "
                    f"(policy: {policy_reason})"
                )
                if not revision:
                    print(
                        "[TranslateGemma] SECURITY: pin a commit revision when remote code is enabled."
                    )
                continue

            # CRITICAL: non-safetensors weights require a separate opt-in from remote code.
            if (
                allow_weight_fallback
                and kwargs.get("use_safetensors") is True
                and _is_safetensors_unavailable_error(load_error)
            ):
                unsafe_allowed, policy_reason = _is_unsafe_weights_allowed()
                if not unsafe_allowed:
                    raise _SafeModelLoadError(
                        "TranslateGemma model loading found no compatible safetensors weights, "
                        f"but non-safetensors weights are denied ({policy_reason}). Set "
                        "TRANSLATEGEMMA_ALLOW_UNSAFE_WEIGHTS=1 only after reviewing the model source."
                    ) from None
                kwargs["use_safetensors"] = False
                print(
                    "[TranslateGemma] SECURITY: loading non-safetensors weights after explicit "
                    f"opt-in ({policy_reason})."
                )
                continue

            _raise_safe_stage_failure(stage, load_error)


def _detect_auth_error(error: Exception) -> bool:
    """
    Detect if error is related to Hugging Face authentication / gating.

    Note: Avoid overly broad "token" matching to prevent false positives like "tokenizer".
    """
    error_str = str(error).lower()
    if any(keyword in error_str for keyword in [
        "401",
        "403",
        "gated",
        "gated repo",
        "requires authentication",
        "forbidden",
        "unauthorized",
        "access denied",
        "authentication required",
        "not authenticated",
    ]):
        return True

    # huggingface_hub sometimes reports gated/private repos as "not a valid model identifier"
    # and suggests authentication. Only treat this as auth-related when that phrase appears.
    return (
        "is not a local folder and is not a valid model identifier" in error_str
        and ("hf auth login" in error_str or "token=" in error_str or "use_auth_token" in error_str)
    )


def _raise_auth_error(repo_id: str):
    """Raise user-friendly error for gated model access issues (TG-004)."""
    raise _SafeModelLoadError(
        f"Failed to access model '{repo_id}' - this may be a gated model.\n\n"
        "To resolve:\n"
        "1. Visit the model page on Hugging Face and accept the license terms\n"
        "2. Authenticate with Hugging Face (one of):\n"
        "   - Run: hf auth login\n"
        "   - Or set: HF_TOKEN=your_token_here (or HUGGING_FACE_HUB_TOKEN)\n"
        "3. Restart ComfyUI"
    ) from None
