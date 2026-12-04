#!/usr/bin/env python3
"""Offline real-package worker for the Transformers matrix.

The worker emits exactly one JSON object and never exposes raw exception text.
API sources:
- https://huggingface.co/docs/transformers/v5.0.0/en/model_doc/auto
- https://huggingface.co/docs/transformers/v5.0.0/en/main_classes/processors
- https://huggingface.co/docs/transformers/v5.0.0/en/main_classes/model
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
import shutil
import sys
import types
import warnings
from collections import OrderedDict
from importlib import import_module
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4


RESULT_SCHEMA_VERSION = 2
REQUIRED_SURFACES = (
    "imports",
    "auto_processor",
    "auto_image_text_model",
    "chat_template",
    "load_kwargs",
    "safetensors_local_load",
    "generation",
    "bnb_config_without_bnb",
    "project_model_loader",
    "snapshot_download_keywords",
    "langid_import",
)
_EXPECTED_LANES = {
    f"py{python.replace('.', '')}-tf{transformers}": (python, transformers)
    for python in ("3.12", "3.13", "3.14")
    for transformers in ("4.57.3", "5.0.0", "5.26.0")
}


class WorkerValidationError(ValueError):
    """Raised before any generated matrix path is mutated."""


def failure_category(error: BaseException) -> str:
    if isinstance(error, ImportError):
        return "IMPORT_FAILURE"
    if isinstance(error, AssertionError):
        return "CONTRACT_FAILURE"
    if isinstance(error, OSError):
        return "IO_FAILURE"
    return "PROBE_FAILURE"


def _register(register: Callable[..., Any], *args: Any) -> None:
    try:
        register(*args, exist_ok=True)
    except TypeError:
        register(*args)


def _probe_imports(context: dict[str, Any]) -> None:
    import torch
    import transformers
    from transformers import (
        AutoConfig,
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        GenerationMixin,
        PretrainedConfig,
        PreTrainedModel,
        PreTrainedTokenizerFast,
        ProcessorMixin,
    )

    assert transformers.__version__ == context["expected_transformers"]
    assert torch.__version__.split("+", 1)[0] == context["expected_torch"]
    assert f"{sys.version_info.major}.{sys.version_info.minor}" == context["expected_python"]
    context.update(
        {
            "torch": torch,
            "transformers_module": transformers,
            "AutoConfig": AutoConfig,
            "AutoModelForImageTextToText": AutoModelForImageTextToText,
            "AutoProcessor": AutoProcessor,
            "BitsAndBytesConfig": BitsAndBytesConfig,
            "GenerationMixin": GenerationMixin,
            "PretrainedConfig": PretrainedConfig,
            "PreTrainedModel": PreTrainedModel,
            "PreTrainedTokenizerFast": PreTrainedTokenizerFast,
            "ProcessorMixin": ProcessorMixin,
        }
    )


def _build_registered_types(context: dict[str, Any]) -> None:
    if "MatrixConfig" in context:
        return
    torch = context["torch"]
    PretrainedConfig = context["PretrainedConfig"]
    PreTrainedModel = context["PreTrainedModel"]
    GenerationMixin = context["GenerationMixin"]
    ProcessorMixin = context["ProcessorMixin"]

    class MatrixConfig(PretrainedConfig):
        model_type = "tg058_matrix"

        def __init__(
            self,
            vocab_size: int = 8,
            hidden_size: int = 4,
            **kwargs: Any,
        ) -> None:
            kwargs.setdefault("bos_token_id", 1)
            kwargs.setdefault("eos_token_id", 2)
            kwargs.setdefault("pad_token_id", 0)
            kwargs.setdefault("is_decoder", True)
            kwargs.setdefault("tie_word_embeddings", False)
            super().__init__(**kwargs)
            self.vocab_size = vocab_size
            self.hidden_size = hidden_size

    class MatrixProcessor(ProcessorMixin):
        attributes = ["tokenizer"]
        tokenizer_class = "AutoTokenizer"

        def __init__(self, tokenizer=None, chat_template: str | None = None, **kwargs: Any) -> None:
            super().__init__(tokenizer)
            self.chat_template = chat_template

    class MatrixModel(PreTrainedModel, GenerationMixin):
        config_class = MatrixConfig
        main_input_name = "input_ids"

        def __init__(self, config: MatrixConfig) -> None:
            super().__init__(config)
            self.embedding = torch.nn.Embedding(config.vocab_size, config.hidden_size)
            self.projection = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            if hasattr(self, "post_init"):
                self.post_init()

        def get_input_embeddings(self):
            return self.embedding

        def set_input_embeddings(self, value):
            self.embedding = value

        def get_output_embeddings(self):
            return self.projection

        def set_output_embeddings(self, value):
            self.projection = value

        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids}

        def forward(self, input_ids=None, **kwargs):
            from transformers.modeling_outputs import CausalLMOutput

            hidden = self.embedding(input_ids)
            return CausalLMOutput(logits=self.projection(hidden))

    _register(context["AutoConfig"].register, MatrixConfig.model_type, MatrixConfig)
    _register(context["AutoProcessor"].register, MatrixConfig, MatrixProcessor)
    _register(context["AutoModelForImageTextToText"].register, MatrixConfig, MatrixModel)
    context.update(
        {
            "MatrixConfig": MatrixConfig,
            "MatrixProcessor": MatrixProcessor,
            "MatrixModel": MatrixModel,
        }
    )


def _probe_auto_processor(context: dict[str, Any]) -> None:
    _build_registered_types(context)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    processor_dir = context["work_dir"] / "processor"
    processor_dir.mkdir(parents=True, exist_ok=True)
    config = context["MatrixConfig"]()
    config.save_pretrained(processor_dir)
    backend = Tokenizer(
        WordLevel(
            vocab={
                "<pad>": 0,
                "<bos>": 1,
                "<eos>": 2,
                "<unk>": 3,
                "matrix-fixture": 4,
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = context["PreTrainedTokenizerFast"](
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    context["MatrixProcessor"](tokenizer=tokenizer).save_pretrained(processor_dir)
    processor = context["AutoProcessor"].from_pretrained(
        processor_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    assert isinstance(processor, context["MatrixProcessor"])
    context["processor"] = processor


def _probe_auto_model(context: dict[str, Any]) -> None:
    _build_registered_types(context)
    model = context["AutoModelForImageTextToText"].from_config(
        context["MatrixConfig"]()
    )
    assert isinstance(model, context["MatrixModel"])
    assert model.can_generate()
    context["model"] = model


def _probe_chat_template(context: dict[str, Any]) -> None:
    processor = context["processor"]
    template = (
        "{% for message in messages %}{{ message['role'] }}:"
        "{% for item in message['content'] %}"
        "{% if item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
        "{% endfor %};{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    conversation = [
        {"role": "user", "content": [{"type": "text", "text": "matrix-fixture"}]}
    ]
    rendered = processor.apply_chat_template(
        conversation,
        chat_template=template,
        add_generation_prompt=True,
        tokenize=False,
    )
    assert rendered == "user:matrix-fixture;assistant:"


def _probe_load_kwargs(context: dict[str, Any]) -> None:
    torch = context["torch"]
    model = context["model"]
    model_dir = context["work_dir"] / "model"
    model.save_pretrained(model_dir, safe_serialization=True)
    context["model_dir"] = model_dir
    context["load_kwargs"] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
        "device_map": None,
        "torch_dtype": torch.float32,
    }


def _probe_local_load(context: dict[str, Any]) -> None:
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        loaded = context["AutoModelForImageTextToText"].from_pretrained(
            context["model_dir"],
            **context["load_kwargs"],
        )
    warning_text = " ".join(str(item.message).casefold() for item in captured)
    assert "torch_dtype" not in warning_text or "deprecated" not in warning_text
    assert isinstance(loaded, context["MatrixModel"])
    assert next(loaded.parameters()).dtype == context["torch"].float32
    context["loaded_model"] = loaded


def _probe_generation(context: dict[str, Any]) -> None:
    torch = context["torch"]
    model = context["loaded_model"]
    input_ids = torch.tensor([[1]], dtype=torch.long)
    generated = model.generate(
        input_ids=input_ids,
        max_new_tokens=1,
        do_sample=False,
        use_cache=False,
    )
    assert tuple(generated.shape) == (1, 2)


def _probe_bnb_config(context: dict[str, Any]) -> None:
    assert importlib.util.find_spec("bitsandbytes") is None
    config = context["BitsAndBytesConfig"](load_in_8bit=True)
    assert config.load_in_8bit is True


def _probe_project_model_loader(context: dict[str, Any]) -> None:
    repo_root = context["repo_root"]
    package = f"_tg075_model_loader_{uuid4().hex}"
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = str(context["work_dir"] / "models")
    had_folder_paths = "folder_paths" in sys.modules
    previous = sys.modules.get("folder_paths")
    sys.modules["folder_paths"] = folder_paths
    try:
        # The facade uses relative imports. Supply package paths without running ComfyUI registration.
        for name, path in ((package, repo_root), (f"{package}.utils", repo_root / "utils")):
            spec = ModuleSpec(name, loader=None, is_package=True)
            spec.submodule_search_locations = [str(path)]
            sys.modules[name] = importlib.util.module_from_spec(spec)
        module = import_module(f"{package}.utils.model_loader")
        assert module.AutoProcessor is not None
        assert module.AutoModelForImageTextToText is not None
        assert module._build_model_device_map("cpu", "cpu") is None
    finally:
        for name in tuple(sys.modules):
            if name == package or name.startswith(f"{package}."):
                del sys.modules[name]
        if had_folder_paths:
            sys.modules["folder_paths"] = previous
        else:
            sys.modules.pop("folder_paths", None)


def _probe_snapshot_download_keywords(context: dict[str, Any]) -> None:
    from huggingface_hub import snapshot_download

    signature = inspect.signature(snapshot_download)
    # Check the installed call boundary without invoking Hub network or cache code.
    signature.bind(repo_id="fixture/fixture", local_dir="fixture", revision=None)
    context["deprecated_snapshot_keywords"] = {
        name: name in signature.parameters
        for name in ("local_dir_use_symlinks", "resume_download")
    }


def _probe_langid_import(context: dict[str, Any]) -> None:
    import langid

    assert importlib.metadata.version("langid") == "1.1.6"
    assert callable(langid.classify)


def _installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", required=True)
    parser.add_argument("--expected-python", required=True)
    parser.add_argument("--expected-transformers", required=True)
    parser.add_argument("--expected-torch", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--work-dir", required=True)
    return parser.parse_args(argv)


def resolve_work_dir(repo_root: Path, lane: str, requested: str | os.PathLike[str]) -> Path:
    actual_repo_root = Path(__file__).resolve().parents[1]
    repo_root = Path(repo_root).resolve()
    if repo_root != actual_repo_root:
        raise WorkerValidationError("REPOSITORY_ROOT_MISMATCH")
    if lane not in _EXPECTED_LANES:
        raise WorkerValidationError("LANE_INVALID")
    expected = repo_root / ".tmp" / "tg075" / "work" / lane
    resolved = Path(requested).resolve()
    # A redirect could otherwise turn cleanup into deletion outside the lane.
    if resolved != expected or expected.resolve() != expected:
        raise WorkerValidationError("WORK_DIRECTORY_MISMATCH")
    return resolved


def _validate_inputs(args: argparse.Namespace) -> tuple[Path, Path]:
    expected_versions = _EXPECTED_LANES.get(args.lane)
    if expected_versions != (args.expected_python, args.expected_transformers):
        raise WorkerValidationError("LANE_VERSION_MISMATCH")
    if args.expected_torch != "2.10.0":
        raise WorkerValidationError("TORCH_VERSION_MISMATCH")
    repo_root = Path(args.repo_root).resolve()
    return repo_root, resolve_work_dir(repo_root, args.lane, args.work_dir)


def _input_failure_payload(args: argparse.Namespace) -> dict[str, Any]:
    surfaces = OrderedDict((surface, "SKIP") for surface in REQUIRED_SURFACES)
    surfaces[REQUIRED_SURFACES[0]] = "FAIL"
    expected = _EXPECTED_LANES.get(args.lane)
    if expected is not None and expected[0] != "3.14":
        surfaces["langid_import"] = "N/A"
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "lane": args.lane if expected is not None else "invalid-lane",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "transformers": None,
        "torch": None,
        "huggingface_hub": None,
        "deprecated_snapshot_keywords": None,
        "command": "python scripts/transformers_matrix_probe.py",
        "result": "FAIL",
        "surfaces": surfaces,
        "error_category": "WORKER_INPUT_INVALID",
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        repo_root, work_dir = _validate_inputs(args)
    except WorkerValidationError:
        print(json.dumps(_input_failure_payload(args), separators=(",", ":")))
        return 1
    if work_dir.exists():
        # The lane directory is generated and validated above; remove only its synthetic probe data.
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    context: dict[str, Any] = {
        "lane": args.lane,
        "expected_python": args.expected_python,
        "expected_transformers": args.expected_transformers,
        "expected_torch": args.expected_torch,
        "repo_root": repo_root,
        "work_dir": work_dir,
    }
    probes: OrderedDict[str, Callable[[dict[str, Any]], None]] = OrderedDict(
        (
            ("imports", _probe_imports),
            ("auto_processor", _probe_auto_processor),
            ("auto_image_text_model", _probe_auto_model),
            ("chat_template", _probe_chat_template),
            ("load_kwargs", _probe_load_kwargs),
            ("safetensors_local_load", _probe_local_load),
            ("generation", _probe_generation),
            ("bnb_config_without_bnb", _probe_bnb_config),
            ("project_model_loader", _probe_project_model_loader),
            ("snapshot_download_keywords", _probe_snapshot_download_keywords),
            ("langid_import", _probe_langid_import),
        )
    )
    surfaces = OrderedDict((surface, "SKIP") for surface in REQUIRED_SURFACES)
    if args.expected_python != "3.14":
        surfaces["langid_import"] = "N/A"
    error_category = None
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        for surface, probe in probes.items():
            if surfaces[surface] == "N/A":
                continue
            try:
                probe(context)
                surfaces[surface] = "PASS"
            except BaseException as error:
                surfaces[surface] = "FAIL"
                error_category = f"{surface.upper()}_{failure_category(error)}"
                break
    passed = error_category is None and all(value in {"PASS", "N/A"} for value in surfaces.values())
    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "lane": args.lane,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "transformers": _installed_version("transformers"),
        "torch": _installed_version("torch"),
        "huggingface_hub": _installed_version("huggingface-hub"),
        "deprecated_snapshot_keywords": context.get("deprecated_snapshot_keywords"),
        "command": "python scripts/transformers_matrix_probe.py",
        "result": "PASS" if passed else "FAIL",
        "surfaces": surfaces,
        "error_category": error_category,
    }
    print(json.dumps(payload, separators=(",", ":")))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
