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


class SnapshotDownloadContractTests(unittest.TestCase):
    def test_snapshot_download_passes_only_supported_keywords(self):
        repo_root = Path(__file__).resolve().parents[1]
        torch = types.ModuleType("torch")
        torch.dtype = object
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = object()
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = Mock(side_effect=OSError("connection timeout"))
        modules = {
            "torch": torch,
            "transformers": transformers,
            "folder_paths": types.ModuleType("folder_paths"),
            "huggingface_hub": hub,
        }
        with patch.dict(sys.modules, modules), patch.dict(
            os.environ, {"TRANSLATEGEMMA_DOWNLOAD_RETRIES": "1"}, clear=True
        ), TemporaryDirectory(dir=repo_root) as cache, redirect_stdout(io.StringIO()):
            loader = load_model_loader(self)
            with self.assertRaisesRegex(RuntimeError, "network download failure"):
                loader.ensure_model_downloaded("google/translategemma-4b-it", cache, "revision")

        hub.snapshot_download.assert_called_once()
        self.assertEqual(hub.snapshot_download.call_args.args, ())
        self.assertEqual(set(hub.snapshot_download.call_args.kwargs), {"repo_id", "local_dir", "revision"})
        hub.snapshot_download.assert_called_once_with(
            repo_id="google/translategemma-4b-it", local_dir=cache, revision="revision"
        )
