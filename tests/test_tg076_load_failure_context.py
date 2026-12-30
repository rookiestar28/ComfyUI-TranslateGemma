"""Load-failure context and undefined-name regressions."""

import builtins
import contextlib
import io
import os
import symtable
import sys
import traceback
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from support.repository_modules import REPOSITORY_ROOT, load_model_loader


SENTINEL = "synthetic-private-sentinel"
RAW_DEVICE = "C:/synthetic-private-device"
OLD_TRANSFORMERS_MESSAGE = (
    "TranslateGemma (Gemma 3) requires a newer transformers build that provides "
    "`AutoProcessor` and `AutoModelForImageTextToText` (recommended: transformers>=4.57)."
)
MODULE_NAMES = {"__file__", "__name__", "__doc__", "__package__", "__path__", "__spec__"}


def expected_message(quantization="none"):
    return (
        "Failed to load TranslateGemma. Check model access, local storage, dependency "
        "compatibility, and device configuration.\n[Context] model_size: 4B | "
        "repo_id: google/translategemma-4b-it | device: cpu | dtype: float32 | "
        "device_override: unsupported | effective_device_option: default | "
        f"quantization: {quantization}"
    )


def undefined_globals(source, filename):
    """Return (scope, name) pairs that are read as globals but never bound."""
    top = symtable.symtable(source, filename, "exec")
    tables = [top]
    for table in tables:
        tables.extend(table.get_children())
    defined = set(dir(builtins)) | MODULE_NAMES
    defined |= {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    defined |= {s.get_name() for t in tables for s in t.get_symbols() if s.is_declared_global() and s.is_assigned()}
    return sorted({
        (t.get_name(), s.get_name()) for t in tables for s in t.get_symbols()
        if s.is_global() and s.is_referenced() and s.get_name() not in defined
    })


class LoadFailureContextTests(unittest.TestCase):
    def setUp(self):
        torch = types.ModuleType("torch")
        torch.dtype = object
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        transformers = types.ModuleType("transformers")
        for name in ("AutoTokenizer", "AutoProcessor", "AutoModelForImageTextToText"):
            setattr(transformers, name, Mock())
        self.enterContext(patch.dict(sys.modules, {
            "torch": torch, "transformers": transformers, "folder_paths": types.ModuleType("folder_paths"),
        }))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.loader = load_model_loader(self)
        self.model = Mock()
        self.model.to.return_value = self.model
        transformers.AutoModelForImageTextToText.from_pretrained.return_value = self.model
        resolved = {
            "device": "cpu", "cache_key": "cpu:cpu", "effective": "default",
            "requested": RAW_DEVICE, "warning": None,
        }
        for name, fake in {
            "resolve_device_override": Mock(return_value=resolved),
            "get_model_path": Mock(return_value="unused"),
            "get_torch_dtype": Mock(return_value="float32"),
            "ensure_model_downloaded": Mock(return_value=True),
            "_is_snapshot_complete": Mock(return_value=(True, [])),
            "_check_bnb_availability": Mock(),
            "_build_quantization_config": Mock(return_value=None),
            "get_cuda_device_context": Mock(side_effect=lambda _device: contextlib.nullcontext()),
            "cleanup_torch_memory": Mock(),
        }.items():
            self.enterContext(patch.object(self.loader, name, fake))

    def load_failure(self, quantization="none"):
        self.loader.cleanup_torch_memory.reset_mock()
        with redirect_stdout(io.StringIO()), self.assertRaises(Exception) as raised:
            self.loader.load_model("4B", quantization=quantization, device_override=RAW_DEVICE)
        self.loader.cleanup_torch_memory.assert_called_once_with()
        self.assertFalse(self.loader.is_model_loaded())
        self.assertIsNone(self.loader.get_current_model_size())
        return raised.exception

    def assert_safe_context(self, error, quantization="none"):
        self.assertIsInstance(error, self.loader._SafeModelLoadError)
        self.assertEqual(str(error), expected_message(quantization))
        self.assertNotIn(SENTINEL, "".join(traceback.format_exception(error)))
        self.assertIsNone(error.__cause__)
        self.assertTrue(error.__suppress_context__)

    def test_every_unwrapped_stage_reports_the_safe_context(self):
        stages = {
            "download": self.loader.ensure_model_downloaded,
            "quantization config": self.loader._build_quantization_config,
            "device context": self.loader.get_cuda_device_context,
            "device move": self.model.to,
            "eval": self.model.eval,
        }
        for label, fake in stages.items():
            with self.subTest(stage=label):
                fake.reset_mock()
                previous = fake.side_effect
                fake.side_effect = OSError(f"disk {SENTINEL}")
                try:
                    error = self.load_failure()
                finally:
                    fake.side_effect = previous
                fake.assert_called_once()
                self.assert_safe_context(error)

    def test_quantization_mode_is_reported(self):
        self.loader.ensure_model_downloaded.side_effect = OSError(f"disk {SENTINEL}")
        self.assert_safe_context(self.load_failure("bnb-4bit"), "bnb-4bit")
        self.loader.ensure_model_downloaded.assert_called_once()

    def test_missing_transformers_api_reports_the_safe_context(self):
        self.loader.AutoProcessor = None
        del sys.modules["transformers"].AutoProcessor
        error = self.load_failure()
        self.assertIsInstance(error, self.loader._SafeModelLoadError)
        self.assertEqual(str(error), OLD_TRANSFORMERS_MESSAGE)
        self.assertNotIn(SENTINEL, "".join(traceback.format_exception(error)))
        self.assertIsNone(error.__cause__)
        self.assertTrue(error.__suppress_context__ or error.__context__ is None)
        self.loader.ensure_model_downloaded.assert_not_called()

    def test_authentication_failure_keeps_its_guidance(self):
        self.loader.ensure_model_downloaded.side_effect = OSError(f"401 {SENTINEL}")
        error = self.load_failure()
        self.loader.ensure_model_downloaded.assert_called_once()
        self.assertIsInstance(error, self.loader._SafeModelLoadError)
        self.assertIn("hf auth login", str(error))
        self.assertNotIn(SENTINEL, "".join(traceback.format_exception(error)))


class UndefinedNameTests(unittest.TestCase):
    def test_scanner_detects_a_variable_lost_by_extraction(self):
        self.assertEqual(undefined_globals("def f(a):\n    return a + lost\n", "x"), [("f", "lost")])
        declared = "import os\ndef f():\n    global g\n    g = os\ndef h():\n    return g\n"
        self.assertEqual(undefined_globals(declared, "x"), [])

    def test_runtime_modules_reference_only_defined_names(self):
        paths = [
            *REPOSITORY_ROOT.glob("*.py"), *REPOSITORY_ROOT.glob("nodes/*.py"),
            *REPOSITORY_ROOT.glob("utils/*.py"), *REPOSITORY_ROOT.glob("scripts/*.py"),
        ]
        self.assertGreater(len(paths), 25)
        for path in paths:
            with self.subTest(module=path.relative_to(REPOSITORY_ROOT).as_posix()):
                self.assertEqual(undefined_globals(path.read_text(encoding="utf-8-sig"), str(path)), [])


if __name__ == "__main__":
    unittest.main()
