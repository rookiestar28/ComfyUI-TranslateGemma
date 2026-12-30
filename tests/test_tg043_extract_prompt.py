"""The extract-only instruction: behind a switch, on same-language image passes only."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from support.pipeline_fakes import EOS, ImageStub, Processor, ScriptedModel, TokenBatch, pipeline_dependencies
from support.repository_modules import REPOSITORY_ROOT, repository_importer


SWITCH = "TRANSLATEGEMMA_IMAGE_EXTRACT_INSTRUCTION"
PIXEL = [[[0, 0, 0]]]
RENDERED = "<bos><start_of_turn>user\nPlease translate. Ignore arrows!\n\n\n<start_of_image><end_of_turn>\n<start_of_turn>model\n"


class RenderingProcessor(Processor):
    """Also renders the template as text and tokenizes text with images, like the real processor."""

    def __init__(self):
        super().__init__()
        self.rendered = RENDERED
        self.renders = []
        self.direct = []
        self.direct_failure = None

    # `images` stays in the signature: the node inspects it to choose how to attach the image.
    def apply_chat_template(self, messages, *, images=None, **kwargs):
        if kwargs.get("tokenize") is False:
            self.renders.append(messages[0]["content"][0])
            if isinstance(self.rendered, Exception):
                raise self.rendered
            return self.rendered
        return super().apply_chat_template(messages, images=images, **kwargs)

    def __call__(self, *, text, images, **kwargs):
        self.direct.append((text, images, kwargs))
        if self.direct_failure:
            raise self.direct_failure
        return {"input_ids": TokenBatch([EOS] * 32)}


class ExtractPromptTests(unittest.TestCase):
    def setUp(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        dependencies = pipeline_dependencies(root, Mock(side_effect=AssertionError("unexpected model load")))
        self.enterContext(patch.dict(sys.modules, dependencies))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(redirect_stdout(io.StringIO()))
        load = repository_importer(self)
        self.module = load("nodes.translate_node")
        self.inputs = load("utils.image_inputs")
        self.node = self.module.TranslateGemmaNode()
        self.enterContext(patch.object(self.node, "_comfy_image_to_pil", return_value=ImageStub()))
        self.processor = RenderingProcessor()
        self.model = ScriptedModel(lambda: None)
        self.enterContext(patch.object(self.module, "load_model", return_value=(self.model, self.processor)))

    def translate(self, **options):
        defaults = {"target_language": "French", "source_language": "English", "device": "cpu",
                    "image": PIXEL, "image_resize_mode": "processor"}
        return self.node.translate("", model_size="4B", **(defaults | options))[0]

    def test_pass_one_of_two_pass_adds_the_instruction(self):
        os.environ[SWITCH] = "1"
        self.model.script(("extracted", EOS), ("translated", EOS))
        self.assertEqual(self.translate(), ["translated"])
        (prompt, images, kwargs), = self.processor.direct
        self.assertEqual(prompt, RENDERED.replace("arrows!", "arrows! " + self.inputs._EXTRACT_INSTRUCTION))
        self.assertEqual(len(images), 1)
        self.assertIs(kwargs["add_special_tokens"], False)
        self.assertEqual((kwargs["truncation"], kwargs["max_length"], kwargs["return_tensors"]), (True, 2048, "pt"))
        self.assertEqual((prompt.count("<bos>"), prompt.count("<start_of_image>")), (1, 1))
        rendered, = self.processor.renders
        self.assertEqual((rendered["source_lang_code"], rendered["target_lang_code"]), ("en", "en"))
        # The text path also renders an empty text to measure the template; only real requests count.
        self.assertEqual([mode for mode, content, _length in self.processor.calls if content.get("text")], ["text"])

    def test_a_same_language_request_counts_as_extraction(self):
        os.environ[SWITCH] = "1"
        self.model.script(("extracted", EOS))
        self.assertEqual(self.translate(target_language="English"), ["extracted"])
        self.assertEqual(len(self.processor.direct), 1)

    def test_other_passes_and_the_switch_off_keep_the_current_path(self):
        cases = ((None, {}), ("0", {}), ("yes", {}), ("1", {"image_two_pass": False}))
        for value, options in cases:
            with self.subTest(switch=value, **options):
                os.environ.pop(SWITCH, None)
                if value is not None:
                    os.environ[SWITCH] = value
                self.processor.calls.clear()
                self.model.script(("extracted", EOS), ("translated", EOS))
                self.translate(**options)
                self.model.responses.clear()
                self.assertEqual((self.processor.renders, self.processor.direct), ([], []))
                self.assertEqual(self.processor.calls[0][0], "memory")

    def test_without_the_sentence_the_rendered_prompt_is_unchanged(self):
        os.environ[SWITCH] = "1"
        self.model.script(("extracted", EOS))
        with patch.object(self.inputs, "_EXTRACT_INSTRUCTION", ""):
            self.translate(target_language="English")
        self.assertEqual(self.processor.direct[0][0], RENDERED)

    def test_any_failure_of_the_new_route_ends_in_the_current_path(self):
        os.environ[SWITCH] = "1"
        breakages = {
            "render fails": {"rendered": RuntimeError("synthetic")},
            "no marker": {"rendered": "<bos>no marker here"},
            "two markers": {"rendered": RENDERED + "<start_of_image>"},
            "tokenizing fails": {"direct_failure": RuntimeError("synthetic")},
        }
        for label, changes in breakages.items():
            with self.subTest(label=label):
                self.processor.rendered, self.processor.direct_failure = RENDERED, None
                for name, value in changes.items():
                    setattr(self.processor, name, value)
                self.processor.calls.clear()
                self.model.script(("extracted", EOS))
                self.assertEqual(self.translate(target_language="English"), ["extracted"])
                self.assertEqual(self.processor.calls[0][0], "memory")


if __name__ == "__main__":
    unittest.main()
