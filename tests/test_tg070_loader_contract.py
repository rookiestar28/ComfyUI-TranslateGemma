"""Contracts for package-relative model loader ownership and compatibility."""

import ast
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import types
import unittest
from collections import Counter
from contextlib import redirect_stdout
from graphlib import TopologicalSorter
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.verify_internal_imports import check_internal_imports
from support.pipeline_fakes import pipeline_dependencies
from support.repository_modules import REPOSITORY_ROOT, repository_importer


LOADER_MODULES = ("model_loader", "hf_load_policy", "model_storage", "device_policy", "quantization")
REPO_ID = "google/translategemma-4b-it"
# Snapshots use canonical AST expressions and UTF-8 rendered diagnostics with synthetic inputs.
EXPORT_SIGNATURES = "f2e4c1154873ab5d7790ed69b6e4743797da5615bdc284233488218565a5b9ef"  # pragma: allowlist secret
DIAGNOSTIC_EXPRESSIONS = "1bdf16c55861e76d373e8a53bc3592401c3e74a5239a6f5545c713d9c6721d91"  # pragma: allowlist secret
DIAGNOSTIC_CASES = "133d19b0ca1a31c4c78447f240d9ffba7d5d4c0517c514d87a87e77d1b8e787e"  # pragma: allowlist secret


def read_module(root, name):
    return ast.parse((root / "utils" / f"{name}.py").read_text(encoding="utf-8"))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def export_signatures(root):
    initializer = read_module(root, "__init__")
    exports = next(
        ast.literal_eval(node.value) for node in initializer.body
        if isinstance(node, ast.Assign) and any(isinstance(name, ast.Name) and name.id == "__all__"
                                                for name in node.targets)
    )
    imports = {
        alias.asname or alias.name: (node.module, alias.name)
        for node in initializer.body if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    def resolve(module, name):
        for node in read_module(root, module).body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (alias.asname or alias.name) == name:
                        return resolve(node.module, alias.name)
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.unparse(node.args), ast.unparse(node.returns) if node.returns else None
            if isinstance(node, ast.ClassDef) and node.name == name:
                return [ast.unparse(base) for base in node.bases]
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets
            ):
                return ast.unparse(node.value)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
                return ast.unparse(node.annotation), ast.unparse(node.value)
        raise AssertionError(f"Unresolved export: {module}.{name}")

    return [(name, resolve(*imports[name])) for name in exports]


def diagnostic_expressions(root, module_names):
    sites = Counter()
    text = Counter()
    for name in module_names:
        tree = read_module(root, name)
        docstrings = {
            node.body[0].value for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and ast.get_docstring(node, clean=False) is not None
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise):
                sites[ast.unparse(node)] += 1
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                sites[ast.unparse(node)] += 1
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docstrings:
                text[node.value] += 1
    return sites, text


class LoaderContractTests(unittest.TestCase):
    def test_modules_and_functions_fit_their_line_budgets(self):
        for name in LOADER_MODULES:
            with self.subTest(module=name):
                source = (REPOSITORY_ROOT / "utils" / f"{name}.py").read_text(encoding="utf-8")
                self.assertLessEqual(len(source.splitlines()), 450 if name == "model_loader" else 600)
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
                        self.assertLessEqual(node.end_lineno - start + 1, 120, node.name)

    def test_exports_and_signatures_match_the_loader_contract(self):
        self.assertEqual(fingerprint(export_signatures(REPOSITORY_ROOT)), EXPORT_SIGNATURES)

    def test_diagnostic_expressions_keep_exact_literal_text(self):
        self.assertEqual(fingerprint(diagnostic_expressions(REPOSITORY_ROOT, LOADER_MODULES)),
                         DIAGNOSTIC_EXPRESSIONS)

    def test_extracted_owners_have_no_import_cycle_or_facade_reference(self):
        graph = {}
        for name in LOADER_MODULES:
            graph[name] = {
                node.module for node in ast.walk(read_module(REPOSITORY_ROOT, name))
                if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module in LOADER_MODULES
            }
            if name != "model_loader":
                self.assertNotIn("model_loader", graph[name], name)
        self.assertEqual(set(TopologicalSorter(graph).static_order()), set(LOADER_MODULES))

    def test_import_verifier_reports_missing_relative_utility_module(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            relative_file = Path("utils", "example.py")
            source = root / relative_file
            source.parent.mkdir()
            source.write_text("from .missing_module import value\n", encoding="utf-8")
            checked, missing = check_internal_imports(root)
        self.assertEqual(checked, 1)
        self.assertEqual(missing, [f"{relative_file}: import '.missing_module' missing module "
                                   f"'{Path('utils', 'missing_module')}'"])


class LoaderDiagnosticTests(unittest.TestCase):
    def capture_cases(self, root):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        directory = self.enterContext(tempfile.TemporaryDirectory(dir=scratch))
        dependencies = pipeline_dependencies(Path(directory), Mock(side_effect=AssertionError("unexpected model load")))
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = Mock()
        dependencies["huggingface_hub"] = hub
        self.enterContext(patch.dict(sys.modules, dependencies))
        loader = repository_importer(self, source_root=root)("utils.model_loader")
        storage = sys.modules[loader.ensure_model_downloaded.__module__]
        result = {}

        def capture(label, call):
            output = io.StringIO()
            with redirect_stdout(output), self.assertRaises(RuntimeError) as raised:
                call()
            result[label] = (type(raised.exception).__name__, str(raised.exception), output.getvalue())

        def invoke_policy(message, stage):
            model = types.SimpleNamespace(from_pretrained=Mock(side_effect=ValueError(message)))
            try:
                loader._load_pretrained_with_security_policy(
                    model, REPO_ID, {"trust_remote_code": False, "use_safetensors": True},
                    repo_id=REPO_ID, revision=None, stage=stage, allow_weight_fallback=(stage == "model"),
                )
            finally:
                model.from_pretrained.assert_called_once()

        with patch.dict(os.environ, {}, clear=True):
            capture("remote-denied", lambda: invoke_policy(
                "requires custom repository code; set trust_remote_code=True", "processor"
            ))
            capture("weights-denied", lambda: invoke_policy("no safetensors weights", "model"))
            capture("authentication", lambda: loader._raise_auth_error(REPO_ID))
            capture("quantization-cpu", lambda: loader._check_bnb_availability("bnb-4bit", "cpu"))
        with (
            patch.dict(os.environ, {"TRANSLATEGEMMA_DOWNLOAD_RETRIES": "2",
                                    "HF_ENDPOINT": "https://endpoint.invalid",
                                    "HTTP_PROXY": "https://proxy.invalid"}, clear=True),
            patch.object(storage, "_is_snapshot_complete", return_value=(False, ["config.json"])) as complete,
            patch.object(time, "sleep") as sleep,
        ):
            hub.snapshot_download.side_effect = OSError("connection timeout synthetic-sentinel")
            capture("download-network", lambda: loader.ensure_model_downloaded(REPO_ID, directory, debug=True))
            self.assertEqual(hub.snapshot_download.call_count, 2)
            complete.assert_called_once_with(directory, debug=True)
            sleep.assert_called_once_with(1)
        return result

    def test_synthetic_loader_diagnostics_match_exact_baseline_bytes(self):
        self.assertEqual(fingerprint(self.capture_cases(REPOSITORY_ROOT)), DIAGNOSTIC_CASES)
