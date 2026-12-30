"""Sanitized download diagnoses must reach the caller of load_model."""

import io
import os
import sys
import tempfile
import time
import traceback
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from support.pipeline_fakes import pipeline_dependencies
from support.repository_modules import REPOSITORY_ROOT, repository_importer


REPO_NAME = "translategemma-4b-it"
GENERIC_PREFIX = "Failed to load TranslateGemma. "
RAW_SENTINEL = "raw-error-sentinel"
ROOT_SENTINEL = "synthetic-private-root-"
PRIVATE_VARIABLES = (
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "HUGGINGFACE_HUB_ENDPOINT",
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
)


class DownloadDiagnosisTests(unittest.TestCase):
    def setUp(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix=ROOT_SENTINEL, dir=scratch)))
        dependencies = pipeline_dependencies(self.root, Mock(side_effect=AssertionError("unexpected model load")))
        self.snapshot_download = dependencies["huggingface_hub"].snapshot_download = Mock()
        self.enterContext(patch.dict(sys.modules, dependencies))
        self.enterContext(patch.dict(os.environ, {"TRANSLATEGEMMA_DOWNLOAD_RETRIES": "1"}, clear=True))
        self.enterContext(patch.object(time, "sleep", Mock()))
        self.loader = repository_importer(self)("utils.model_loader")
        self.cleanup = self.enterContext(patch.object(self.loader, "cleanup_torch_memory"))

    def load_failure(self):
        self.cleanup.reset_mock()
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(RuntimeError) as raised:
            self.loader.load_model("4B")
        error = raised.exception
        self.cleanup.assert_called_once_with()
        self.assertFalse(self.loader.is_model_loaded())
        self.assertIsInstance(error, self.loader._SafeModelLoadError)
        # No chained exception may render; sites raised outside a handler have no context to suppress.
        self.assertIsNone(error.__cause__)
        self.assertTrue(error.__suppress_context__ or error.__context__ is None)
        rendered = "".join(traceback.format_exception(error))
        exposed = str(error) + rendered + output.getvalue()
        for forbidden in (RAW_SENTINEL, ROOT_SENTINEL, *(os.environ.get(name) for name in PRIVATE_VARIABLES)):
            if forbidden:
                self.assertNotIn(forbidden, exposed)
        return str(error)

    def download_failure(self, category):
        self.snapshot_download.reset_mock()
        self.snapshot_download.side_effect = OSError(f"{category} {RAW_SENTINEL} {self.root}")
        message = self.load_failure()
        self.snapshot_download.assert_called_once()
        return message

    def test_network_disk_and_unknown_failures_show_cause_and_hint(self):
        for kind, category, hint in (
            ("network", "connection timeout", "set `HF_ENDPOINT` to a mirror URL"),
            ("disk", "no space left on device", "Check free disk space and write permissions"),
            ("unknown", "unexpected condition", "Retry later and check the full stack trace"),
        ):
            with self.subTest(kind=kind):
                message = self.download_failure(category)
                self.assertIn(f"[Cause]\n{kind} download failure (OSError)", message)
                self.assertIn("[Hint]\n", message)
                self.assertIn(hint, message)

    def test_authentication_failure_shows_the_login_steps(self):
        message = self.download_failure("403 access denied")
        self.assertIn("access denied", message)
        self.assertIn("hf auth login", message)
        self.assertIn("HF_TOKEN", message)

    def test_environment_values_are_reported_only_as_presence(self):
        for proxy_names in (("HTTP_PROXY", "HTTPS_PROXY"), ("http_proxy", "https_proxy")):
            names = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "HUGGINGFACE_HUB_ENDPOINT", *proxy_names)
            values = {name: f"synthetic-private-value-{index}" for index, name in enumerate(names)}
            for category in ("connection timeout", "403 access denied"):
                with self.subTest(proxy_names=proxy_names, category=category), patch.dict(os.environ, values):
                    message = self.download_failure(category)
                    if category == "connection timeout":
                        self.assertIn("Custom HF endpoint configured", message)
                        self.assertIn("Proxy configured via HTTP(S)_PROXY", message)

    def test_ignored_endpoint_variable_is_explained(self):
        with patch.dict(os.environ, {"HUGGINGFACE_HUB_ENDPOINT": "synthetic-private-ignored"}):
            message = self.download_failure("connection timeout")
        self.assertIn("HUGGINGFACE_HUB_ENDPOINT is not read by huggingface_hub", message)

    def test_unwritable_destination_reaches_the_user(self):
        destination = self.root / "TranslateGemma" / REPO_NAME
        destination.parent.mkdir(parents=True)
        destination.write_text("a file blocks the model folder", encoding="utf-8")
        message = self.load_failure()
        self.assertTrue(message.startswith("Unable to create the configured model download destination."))
        self.snapshot_download.assert_not_called()

    def test_incomplete_snapshot_after_download_reaches_the_user(self):
        message = self.load_failure()
        self.assertTrue(message.startswith("Download completed but snapshot still incomplete. Missing: config.json"))
        self.snapshot_download.assert_called_once()

    def test_old_transformers_message_reaches_the_user(self):
        self.loader.AutoProcessor = None
        del sys.modules["transformers"].AutoProcessor
        message = self.load_failure()
        self.assertTrue(message.startswith("TranslateGemma (Gemma 3) requires a newer transformers build"))
        self.snapshot_download.assert_not_called()

    def test_unexpected_runtime_error_stays_generic(self):
        failing = Mock(side_effect=RuntimeError(f"{RAW_SENTINEL} {self.root}"))
        with patch.object(self.loader, "ensure_model_downloaded", failing):
            message = self.load_failure()
        failing.assert_called_once()
        self.assertTrue(message.startswith(GENERIC_PREFIX))
        self.assertNotIn("[Hint]", message)


if __name__ == "__main__":
    unittest.main()
