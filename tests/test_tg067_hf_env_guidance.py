import io
import os
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from support.repository_modules import load_model_loader

LOADER_PATH = Path(__file__).resolve().parents[1] / "utils" / "model_loader.py"
REPO_ID = "google/translategemma-4b-it"
UNSUPPORTED_ENDPOINT = "HUGGINGFACE_HUB_ENDPOINT"
RECOGNIZED_HINT = "Custom HF endpoint configured"
IGNORED_HINT = "HUGGINGFACE_HUB_ENDPOINT is not read by huggingface_hub"


class HuggingFaceEnvironmentGuidanceTests(unittest.TestCase):
    def setUp(self):
        torch = types.ModuleType("torch")
        torch.dtype = object
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = object()
        transformers.AutoProcessor = object()
        transformers.AutoModelForImageTextToText = object()
        hub = types.ModuleType("huggingface_hub")
        self.snapshot_download = hub.snapshot_download = Mock()
        module_patch = patch.dict(
            sys.modules,
            {
                "torch": torch,
                "transformers": transformers,
                "folder_paths": types.ModuleType("folder_paths"),
                "huggingface_hub": hub,
            },
        )
        self.enterContext(module_patch)
        self.loader = load_model_loader(self)
        self.local_dir = self.enterContext(TemporaryDirectory(dir=LOADER_PATH.parents[1]))

    def download_failure(self, config, error):
        self.snapshot_download.reset_mock()
        self.snapshot_download.side_effect = error
        output = io.StringIO()
        with patch.dict(os.environ, {**config, "TRANSLATEGEMMA_DOWNLOAD_RETRIES": "1"}, clear=True):
            with redirect_stdout(output), self.assertRaises(RuntimeError) as raised:
                self.loader.ensure_model_downloaded(REPO_ID, self.local_dir, debug=True)
        self.snapshot_download.assert_called_once()
        self.assertEqual(self.snapshot_download.call_args.kwargs["repo_id"], REPO_ID)
        return str(raised.exception), output.getvalue()

    def test_auth_guidance_names_the_supported_variables(self):
        download_message, _ = self.download_failure({}, OSError("403 access denied"))
        with self.assertRaises(RuntimeError) as raised:
            self.loader._raise_auth_error(REPO_ID)
        for message in (download_message, str(raised.exception)):
            self.assertIn("HF_TOKEN", message)
            self.assertIn("HUGGING_FACE_HUB_TOKEN", message)
        for module_path in (LOADER_PATH, LOADER_PATH.with_name("hf_load_policy.py"),
                            LOADER_PATH.with_name("model_storage.py")):
            self.assertNotIn("HUGGINGFACE_HUB_TOKEN", module_path.read_text(encoding="utf-8"))

    def test_endpoint_guidance_distinguishes_recognized_and_ignored_variables(self):
        for config, recognized, ignored in (
            ({}, False, False),
            ({UNSUPPORTED_ENDPOINT: "unsupported-sentinel"}, False, True),
            ({"HF_ENDPOINT": "recognized-sentinel"}, True, False),
            ({"HF_ENDPOINT": "recognized-sentinel", UNSUPPORTED_ENDPOINT: "unsupported-sentinel"}, True, False),
        ):
            with self.subTest(variables=tuple(config)):
                message, _ = self.download_failure(config, OSError("connection timeout"))
                self.assertEqual(RECOGNIZED_HINT in message, recognized)
                self.assertEqual(IGNORED_HINT in message, ignored)
                self.assertIn("set `HF_ENDPOINT` to a mirror URL", message)
                self.assertEqual(message.count(UNSUPPORTED_ENDPOINT), int(ignored))

    def test_neither_environment_values_nor_raw_error_content_are_reported(self):
        for proxy_names in (("HTTP_PROXY", "HTTPS_PROXY"), ("http_proxy", "https_proxy")):
            with self.subTest(proxy_names=proxy_names):
                config = {
                    name: f"synthetic-private-sentinel-{index}"
                    for index, name in enumerate(
                        ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", UNSUPPORTED_ENDPOINT, *proxy_names)
                    )
                }
                raw_content = f"raw-error-sentinel {self.local_dir} {' '.join(config.values())}"
                for category in ("connection timeout", "403 access denied"):
                    message, output = self.download_failure(config, OSError(f"{category} {raw_content}"))
                    for forbidden in ("raw-error-sentinel", self.local_dir, *config.values()):
                        self.assertNotIn(forbidden, message + output)


if __name__ == "__main__":
    unittest.main()
