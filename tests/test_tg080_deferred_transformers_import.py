"""Registering the node must not import transformers; the first model load does."""

import builtins
import io
import os
import sys
import tempfile
import traceback
import unittest
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from support.pipeline_fakes import pipeline_dependencies
from support.repository_modules import REPOSITORY_ROOT


SENTINEL = "synthetic-private-sentinel"
OLD_TRANSFORMERS_MESSAGE = (
    "TranslateGemma (Gemma 3) requires a newer transformers build that provides "
    "`AutoProcessor` and `AutoModelForImageTextToText` (recommended: transformers>=4.57)."
)


class DeferredTransformersImportTests(unittest.TestCase):
    def setUp(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        dependencies = pipeline_dependencies(root, Mock(side_effect=AssertionError("unexpected model load")))
        self.transformers = dependencies["transformers"]
        self.transformers.AutoProcessor = Mock(name="AutoProcessor")
        self.transformers.AutoModelForImageTextToText = Mock(name="AutoModelForImageTextToText")
        self.enterContext(patch.dict(sys.modules, dependencies))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.requests = []
        self.import_fails = False
        real_import = builtins.__import__

        def recording_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and name.split(".")[0] == "transformers":
                self.requests.append(tuple(fromlist or ()))
                if self.import_fails:
                    raise ImportError(SENTINEL)
            return real_import(name, globals, locals, fromlist, level)

        self.enterContext(patch.object(builtins, "__import__", recording_import))

    def import_package(self):
        name = f"_translategemma_package_{uuid4().hex}"
        spec = spec_from_file_location(
            name, REPOSITORY_ROOT / "__init__.py", submodule_search_locations=[str(REPOSITORY_ROOT)]
        )
        package = module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
        return package, sys.modules[f"{name}.utils.model_loader"]

    def prepare_loader(self):
        _, loader = self.import_package()
        for name, fake in {
            "ensure_model_downloaded": Mock(return_value=True),
            "_is_snapshot_complete": Mock(return_value=(True, [])),
            "cleanup_torch_memory": Mock(),
        }.items():
            self.enterContext(patch.object(loader, name, fake))
        return loader

    def load(self, loader):
        with redirect_stdout(io.StringIO()):
            return loader.load_model("4B", device_override="cpu")

    def assert_guidance(self, loader):
        with redirect_stdout(io.StringIO()), self.assertRaises(loader._SafeModelLoadError) as raised:
            loader.load_model("4B", device_override="cpu")
        self.assertEqual(str(raised.exception), OLD_TRANSFORMERS_MESSAGE)
        self.assertNotIn(SENTINEL, "".join(traceback.format_exception(raised.exception)))
        loader.ensure_model_downloaded.assert_not_called()

    def test_package_registers_when_the_transformers_import_raises(self):
        self.import_fails = True
        package, _ = self.import_package()
        self.assertIn("TranslateGemma", package.NODE_CLASS_MAPPINGS)

    def test_only_the_first_load_requests_transformers(self):
        loader = self.prepare_loader()
        self.assertEqual(self.requests, [])
        self.load(loader)
        self.assertEqual(len(self.requests), 1)
        self.transformers.AutoModelForImageTextToText.from_pretrained.assert_called_once()
        with redirect_stdout(io.StringIO()):
            loader.unload_current_model()
        self.load(loader)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.transformers.AutoModelForImageTextToText.from_pretrained.call_count, 2)

    def test_unavailable_transformers_gives_the_existing_guidance_before_download(self):
        self.import_fails = True
        self.assert_guidance(self.prepare_loader())

    def test_missing_class_gives_the_existing_guidance_before_download(self):
        del self.transformers.AutoModelForImageTextToText
        self.assert_guidance(self.prepare_loader())

    def test_a_failed_import_is_retried_by_the_next_load(self):
        self.import_fails = True
        loader = self.prepare_loader()
        self.assert_guidance(loader)
        self.import_fails = False
        self.load(loader)
        self.assertEqual(len(self.requests), 2)
        loader.ensure_model_downloaded.assert_called_once()

    def test_classes_set_by_a_caller_are_used_as_they_are(self):
        loader = self.prepare_loader()
        processor_class, model_class = Mock(), Mock()
        loader.AutoProcessor, loader.AutoModelForImageTextToText = processor_class, model_class
        self.load(loader)
        self.assertEqual(self.requests, [])
        processor_class.from_pretrained.assert_called_once()
        model_class.from_pretrained.assert_called_once()

    def test_one_caller_class_survives_the_import_of_the_other(self):
        loader = self.prepare_loader()
        processor_class = Mock()
        loader.AutoProcessor = processor_class
        self.load(loader)
        self.assertEqual(len(self.requests), 1)
        self.assertIs(loader.AutoProcessor, processor_class)
        processor_class.from_pretrained.assert_called_once()
        self.transformers.AutoProcessor.from_pretrained.assert_not_called()
        self.transformers.AutoModelForImageTextToText.from_pretrained.assert_called_once()


if __name__ == "__main__":
    unittest.main()
