"""Model roots, local snapshot validation, and explicit model downloads."""

import os
from typing import Callable, NoReturn, Optional

import folder_paths

from .hf_load_policy import _SafeModelLoadError


def get_model_dir() -> str:
    """
    Return the default base directory for TranslateGemma models without creating it.

    Registered ComfyUI ``LLM`` roots are already ordered by the host, including
    any ``is_default`` promotion. When none are registered, retain the existing
    canonical/legacy destination rule beneath ``folder_paths.models_dir``.

    Returns:
        Base directory path for model storage
    """
    registered_roots = _get_registered_llm_roots()
    if registered_roots:
        return os.path.join(registered_roots[0], "TranslateGemma")
    return _get_unregistered_default_model_dir()


def _normalize_model_base(path: str) -> tuple[str, str]:
    """Return an absolute base path and its platform-aware deduplication key."""
    normalized = os.path.abspath(os.path.normpath(path))
    return normalized, os.path.normcase(normalized)


def _get_registered_llm_roots() -> list[str]:
    """Read ComfyUI's ordered ``LLM`` roots without mutating host registration."""
    get_folder_paths = getattr(folder_paths, "get_folder_paths", None)
    if not callable(get_folder_paths):
        return []

    try:
        configured_roots = get_folder_paths("LLM")
    except KeyError:
        return []
    except Exception:
        raise RuntimeError(
            "Unable to read ComfyUI registered LLM model paths. Check the host's "
            "extra model path configuration."
        ) from None

    if not isinstance(configured_roots, (list, tuple)):
        raise RuntimeError("ComfyUI registered LLM model paths must be an ordered list.")

    roots = []
    seen = set()
    for configured_root in configured_roots:
        if not isinstance(configured_root, str) or not configured_root.strip():
            raise RuntimeError("ComfyUI registered LLM model paths contain an invalid entry.")
        normalized, key = _normalize_model_base(configured_root)
        if key not in seen:
            seen.add(key)
            roots.append(normalized)
    return roots


def _get_unregistered_default_model_dir() -> str:
    models_dir, _ = _normalize_model_base(folder_paths.models_dir)
    llm_root = os.path.join(models_dir, "LLM")
    canonical = os.path.join(llm_root, "TranslateGemma")
    legacy = os.path.join(models_dir, "translate_gemma")
    if os.path.exists(llm_root) or not os.path.exists(legacy):
        return canonical
    return legacy


def _get_model_base_candidates(registered_roots: list[str]) -> list[str]:
    """Build ordered read candidates while preserving first occurrence."""
    models_dir, _ = _normalize_model_base(folder_paths.models_dir)
    raw_candidates = [
        *(os.path.join(root, "TranslateGemma") for root in registered_roots),
        os.path.join(models_dir, "LLM", "TranslateGemma"),
        os.path.join(models_dir, "translate_gemma"),
    ]
    candidates = []
    seen = set()
    for candidate in raw_candidates:
        normalized, key = _normalize_model_base(candidate)
        if key not in seen:
            seen.add(key)
            candidates.append(normalized)
    return candidates


def get_model_path(repo_id: str) -> str:
    """
    Resolve the local path for a specific model repo without creating directories.

    Args:
        repo_id: HuggingFace repo ID (e.g., "google/translategemma-4b-it")

    Returns:
        Directory path for this specific model
    """
    repo_name = repo_id.rsplit("/", 1)[-1]
    if not repo_name or repo_name in {".", ".."} or os.path.basename(repo_name) != repo_name:
        raise ValueError("Invalid model repository identifier.")

    registered_roots = _get_registered_llm_roots()
    base_candidates = _get_model_base_candidates(registered_roots)

    # IMPORTANT: search every root for the requested complete snapshot before
    # choosing a download destination; eager selection can pick another model
    # size or write a duplicate model onto the wrong disk.
    for base_dir in base_candidates:
        candidate = os.path.join(base_dir, repo_name)
        is_complete, _ = _is_snapshot_complete(candidate, debug=False)
        if is_complete:
            return candidate

    default_base = (
        os.path.join(registered_roots[0], "TranslateGemma")
        if registered_roots
        else _get_unregistered_default_model_dir()
    )
    return os.path.join(default_base, repo_name)


def _weights_present(local_dir: str) -> bool:
    """
    Check if model weights are present in local_dir (TG-016).

    Looks for *.safetensors (preferred) or *.bin files.

    Note: TG-027 adds `_is_snapshot_complete()` for stricter validation.
    This function is kept for backward compat but deprecated.
    """
    if not os.path.isdir(local_dir):
        return False

    for root, _, files in os.walk(local_dir):
        for f in files:
            if f.endswith(".safetensors") or f.endswith(".bin"):
                return True
    return False


def _weight_index_missing_entries(local_dir: str, index_filename: str) -> list[str]:
    """Validate an atomic local shard index without exposing filesystem paths."""
    import json

    index_path = os.path.join(local_dir, index_filename)
    try:
        with open(index_path, "r", encoding="utf-8") as index_file:
            index_data = json.load(index_file)
    except (json.JSONDecodeError, OSError) as error:
        return [f"{index_filename} (parse error: {type(error).__name__})"]

    if not isinstance(index_data, dict):
        return [f"{index_filename} (expected an object)"]
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return [f"{index_filename} (weight_map must be a non-empty object)"]

    local_root = os.path.abspath(local_dir)
    shard_files = set()
    for tensor_name, shard in weight_map.items():
        if (
            not isinstance(tensor_name, str)
            or not tensor_name
            or not isinstance(shard, str)
            or not shard
        ):
            return [f"{index_filename} (invalid weight_map entry)"]
        normalized_shard = os.path.normpath(shard)
        if (
            os.path.isabs(shard)
            or normalized_shard in {".", ".."}
            or normalized_shard.startswith(".." + os.sep)
        ):
            return [f"{index_filename} (invalid shard path)"]
        shard_path = os.path.abspath(os.path.join(local_root, normalized_shard))
        try:
            if os.path.commonpath((local_root, shard_path)) != local_root:
                return [f"{index_filename} (invalid shard path)"]
        except ValueError:
            return [f"{index_filename} (invalid shard path)"]
        shard_files.add((shard, shard_path))

    return [
        f"shard: {name}"
        for name, path in sorted(shard_files)
        if not os.path.isfile(path)
    ]


def _is_snapshot_complete(local_dir: str, debug: bool = False) -> tuple[bool, list[str]]:
    """
    Check if model snapshot in local_dir is complete (TG-027).

    Performs stricter validation than `_weights_present()`:
    1. Required metadata: config.json + tokenizer/processor config
    2. Weights completeness:
       - If sharded (model.safetensors.index.json): verify all shards exist
       - Else: verify single weight file exists

    Args:
        local_dir: Model directory to check
        debug: Print detailed missing file info

    Returns:
        Tuple of (is_complete, missing_files_list)
    """
    if not os.path.isdir(local_dir):
        return False, ["directory does not exist"]

    missing = []

    # 1. Check required metadata (stricter for manual/offline snapshots)
    # NOTE: We intentionally require more than "just config + weights" so that
    # users who manually copy a partial folder get an actionable "incomplete
    # snapshot" message before runtime load fails with a vague network/cache error.
    required_metadata = [
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "processor_config.json",
        "preprocessor_config.json",
    ]

    for f in required_metadata:
        if not os.path.isfile(os.path.join(local_dir, f)):
            missing.append(f)

    # Tokenizer vocabulary/model artifact (name varies by tokenizer implementation).
    tokenizer_artifacts_any = [
        "tokenizer.json",
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
    ]
    tokenizer_artifact_found = any(
        os.path.isfile(os.path.join(local_dir, f)) for f in tokenizer_artifacts_any
    )
    if not tokenizer_artifact_found:
        missing.append("tokenizer artifact (any of: " + ", ".join(tokenizer_artifacts_any) + ")")

    # 2. Check weights completeness
    index_file = os.path.join(local_dir, "model.safetensors.index.json")

    if os.path.isfile(index_file):
        missing.extend(
            _weight_index_missing_entries(local_dir, "model.safetensors.index.json")
        )
    else:
        # Single-file weights
        single_weight_files = ["model.safetensors", "pytorch_model.bin"]
        weight_found = any(
            os.path.isfile(os.path.join(local_dir, f)) for f in single_weight_files
        )
        if not weight_found:
            # Also check for sharded bin files
            bin_index = os.path.join(local_dir, "pytorch_model.bin.index.json")
            if os.path.isfile(bin_index):
                missing.extend(
                    _weight_index_missing_entries(local_dir, "pytorch_model.bin.index.json")
                )
            else:
                missing.append("weights (expected model.safetensors or pytorch_model.bin)")

    is_complete = len(missing) == 0

    if debug and missing:
        capped = missing[:5]
        suffix = f" (+{len(missing)-5} more)" if len(missing) > 5 else ""
        print(f"[TranslateGemma] Incomplete snapshot, missing: {', '.join(capped)}{suffix}")

    return is_complete, missing


def ensure_model_downloaded(
    repo_id: str,
    local_dir: str,
    revision: Optional[str] = None,
    debug: bool = False,
) -> bool:
    """
    Ensure model is downloaded to local_dir using huggingface_hub (TG-016/TG-027).

    TG-027: Uses `_is_snapshot_complete()` for stricter validation and supports
    resumable downloads for incomplete snapshots.

    Args:
        repo_id: HuggingFace repo ID
        local_dir: Target directory for download
        revision: Optional revision (commit hash or tag)
        debug: Print detailed diagnostics

    Returns:
        True if download was performed or skipped (snapshot complete)

    Raises:
        RuntimeError: If download fails (with actionable auth instructions if applicable)
    """
    # TG-027: Use stricter completeness check
    is_complete, missing = _is_snapshot_complete(local_dir, debug=debug)

    if is_complete:
        print("[TranslateGemma] Snapshot complete in configured model cache; skipping download")
        return True

    # Snapshot incomplete or missing
    initial_missing = list(missing)

    if os.path.isdir(local_dir) and missing:
        print(f"[TranslateGemma] Incomplete snapshot detected, will resume download...")
        capped = missing[:5]
        suffix = f" (+{len(missing)-5} more)" if len(missing) > 5 else ""
        print(f"[TranslateGemma] Missing files/components: {', '.join(capped)}{suffix}")
        print(
            "[TranslateGemma] Manual/offline snapshots must include tokenizer + processor metadata "
            "(e.g. tokenizer_config.json, special_tokens_map.json, processor_config.json, "
            "preprocessor_config.json, and a tokenizer model/json file)."
        )

    try:
        os.makedirs(local_dir, exist_ok=True)
    except OSError:
        raise _SafeModelLoadError(
            "Unable to create the configured model download destination. Configure a writable "
            "default LLM root in ComfyUI and retry. No alternate model root was selected."
        ) from None

    # Try huggingface_hub.snapshot_download
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "[TranslateGemma] WARNING: huggingface_hub not available, "
            "falling back to transformers implicit download"
        )
        return False

    print(f"[TranslateGemma] Downloading {repo_id} to configured model cache...")
    if revision:
        print("[TranslateGemma] Using configured revision")

    # TG-052: Clearer download diagnostics + small retry loop
    retries_env = os.environ.get("TRANSLATEGEMMA_DOWNLOAD_RETRIES", "").strip()
    try:
        max_attempts = max(1, int(retries_env)) if retries_env else 2
    except Exception:
        max_attempts = 2
    last_exc = _retry_download(snapshot_download, repo_id, local_dir, revision, max_attempts, debug)
    if last_exc is not None:
        _raise_download_failure(repo_id, initial_missing, last_exc)

    print("[TranslateGemma] Download complete in configured model cache")

    # TG-027: Post-download verification
    is_complete_after, missing_after = _is_snapshot_complete(local_dir, debug=debug)
    if not is_complete_after:
        capped = missing_after[:5]
        raise _SafeModelLoadError(
            f"Download completed but snapshot still incomplete. "
            f"Missing: {', '.join(capped)}. "
            "Try deleting the incomplete model cache folder and retrying."
        )

    return True


def _classify_download_error(exc: Exception) -> tuple[str, str]:
    """
    Best-effort error classification with actionable hints.

    Returns:
        (kind, hint)
        kind in {"auth", "network", "disk", "unknown"}
    """
    error_str = str(exc)
    lower = error_str.lower()

    # Auth / gated / forbidden
    auth_keywords = [
        "401",
        "403",
        "gated",
        "forbidden",
        "unauthorized",
        "access denied",
        "requires authentication",
        "invalid token",
    ]
    if any(kw in lower for kw in auth_keywords):
        return (
            "auth",
            "This model may be gated or require authentication. "
            "Accept the license on Hugging Face and set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`), then retry.",
        )

    # Disk / permissions
    disk_keywords = [
        "no space left on device",
        "disk full",
        "not enough space",
        "permission denied",
        "access is denied",
        "read-only file system",
        "readonly file system",
    ]
    if any(kw in lower for kw in disk_keywords):
        return (
            "disk",
            "Check free disk space and write permissions for the model cache directory, then retry. "
            "Tip: try deleting the incomplete folder and re-downloading.",
        )

    # Network / connectivity (common behind firewalls / blocked regions)
    network_keywords = [
        "timed out",
        "timeout",
        "connection error",
        "connection aborted",
        "connection reset",
        "connection refused",
        "max retries exceeded",
        "name or service not known",
        "temporary failure in name resolution",
        "dns",
        "proxy",
        "ssl",
        "tls",
        "certificate verify failed",
        "remote end closed connection",
    ]
    if any(kw in lower for kw in network_keywords):
        return (
            "network",
            "Network issue while contacting Hugging Face. This can happen behind a firewall, unstable network, "
            "or in regions where `huggingface.co` is blocked (e.g. some China networks). "
            "Options:\n"
            "- Configure a proxy: set `HTTP_PROXY` / `HTTPS_PROXY`\n"
            "- Use a mirror endpoint (community): set `HF_ENDPOINT` to a mirror URL\n"
            "- Offline: download the model on another machine and copy files into the cache dir, then restart ComfyUI",
        )

    return ("unknown", "Retry later and check the full stack trace for details.")


def _retry_download(
    snapshot_download: Callable[..., object],
    repo_id: str,
    local_dir: str,
    revision: str | None,
    max_attempts: int,
    debug: bool,
) -> Exception | None:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            if max_attempts > 1:
                print(f"[TranslateGemma] Download attempt {attempt}/{max_attempts}")
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                revision=revision,
            )
            last_exc = None
            break
        except Exception as e:
            last_exc = e
            kind, hint = _classify_download_error(e)
            if debug:
                print(f"[TranslateGemma] Download error classified as: {kind}")
            if attempt < max_attempts:
                # Basic backoff (1s, 2s, 4s...)
                backoff = 2 ** (attempt - 1)
                print(
                    f"[TranslateGemma] Download failed (kind={kind}, "
                    f"error_type={type(e).__name__})"
                )
                print(f"[TranslateGemma] Retrying in {backoff}s... ({hint})")
                try:
                    import time

                    time.sleep(backoff)
                except Exception:
                    pass
            else:
                break
    return last_exc


def _raise_download_failure(repo_id: str, initial_missing: list[str], last_exc: Exception) -> NoReturn:
    kind, hint = _classify_download_error(last_exc)

    if initial_missing:
        capped = initial_missing[:5]
        suffix = f" (+{len(initial_missing)-5} more)" if len(initial_missing) > 5 else ""
        print(
            "[TranslateGemma] Local snapshot is still incomplete and online recovery failed. "
            f"Missing: {', '.join(capped)}{suffix}"
        )

    # Keep the legacy auth flow message (more explicit)
    if kind == "auth":
        raise _SafeModelLoadError(
            f"Failed to download model '{repo_id}' - access denied.\n\n"
            "To resolve:\n"
            "1. Visit the model page on Hugging Face and accept the license terms\n"
            "2. Authenticate with Hugging Face (one of):\n"
            "   - Run: hf auth login\n"
            "   - Or set: HF_TOKEN=your_token_here (or HUGGING_FACE_HUB_TOKEN)\n"
            "3. Restart ComfyUI"
        ) from None

    # IMPORTANT: report endpoint presence only. The unsupported alias cannot activate a mirror.
    endpoint = os.environ.get("HF_ENDPOINT")
    proxy_http = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") or ""
    proxy_https = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""

    extra_lines = []
    if endpoint:
        extra_lines.append("- Custom HF endpoint configured")
    elif os.environ.get("HUGGINGFACE_HUB_ENDPOINT"):
        extra_lines.append("- HUGGINGFACE_HUB_ENDPOINT is not read by huggingface_hub. Use HF_ENDPOINT.")
    if proxy_http or proxy_https:
        extra_lines.append("- Proxy configured via HTTP(S)_PROXY")

    extra_context = ("\n\n[Env]\n" + "\n".join(extra_lines)) if extra_lines else ""

    local_snapshot_context = ""
    if initial_missing:
        local_snapshot_context = (
            "\n\n[Local snapshot check]\n"
            f"Incomplete local snapshot detected (missing: {', '.join(initial_missing[:8])}"
            + (f", +{len(initial_missing)-8} more" if len(initial_missing) > 8 else "")
            + ")."
        )

    raise _SafeModelLoadError(
        f"Failed to download model '{repo_id}'.\n\n"
        f"[Cause]\n{kind} download failure ({type(last_exc).__name__})\n\n"
        f"[Hint]\n{hint}\n\n"
        "[Cache dir]\n[configured model cache]"
        f"{local_snapshot_context}"
        f"{extra_context}"
    ) from None
