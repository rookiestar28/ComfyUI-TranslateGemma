"""Auto-continue must translate the missing paragraphs, not its own instruction."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from support.pipeline_fakes import END_OF_TURN, EOS, Processor, ScriptedModel, pipeline_dependencies
from support.repository_modules import REPOSITORY_ROOT, repository_importer


FIRST = "first " + "a" * 200
SECOND = "second " + "b" * 200
THIRD = "third " + "c" * 200
FOURTH = "fourth " + "d" * 200
SOURCE = "\r\n\r\n".join((FIRST, SECOND, THIRD))


class AutoContinueRequestTests(unittest.TestCase):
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
        self.node = self.module.TranslateGemmaNode()
        self.processor = Processor()
        self.model = ScriptedModel(lambda: None)
        self.enterContext(patch.object(self.module, "load_model", return_value=(self.model, self.processor)))

    def translate(self, text=SOURCE, **options):
        defaults = {"target_language": "French", "source_language": "English", "device": "cpu",
                    "long_text_strategy": "auto-continue", "prompt_mode": "structured"}
        return self.node.translate(text, model_size="4B", **(defaults | options))[0]

    def requests(self):
        # The node renders an empty text before each request to measure the template itself.
        return [content for _mode, content, _max_length in self.processor.calls if content["text"]]

    def test_the_missing_paragraphs_are_translated_from_the_source(self):
        self.model.script(("uno", END_OF_TURN), ("dos\n\ntres", EOS))
        self.assertEqual(self.translate(), ["uno\r\n\r\ndos\n\ntres"])
        self.assertEqual(len(self.model.calls), 2)
        first, second = self.requests()
        self.assertEqual(second["text"], f"{SECOND}\r\n\r\n{THIRD}")
        self.assertEqual(second["source_lang_code"], "en")
        self.assertEqual(second["target_lang_code"], "fr")
        for request in (first, second):
            self.assertNotIn("Continue translat", request["text"])
            self.assertNotIn("Translation so far", request["text"])

    def test_a_complete_translation_is_never_extended(self):
        for output in ("uno\n\ndos\n\ntres", "uno\ndos\ntres", "uno\ndos\ntres\ncuatro"):
            with self.subTest(output=output):
                self.model.calls.clear()
                self.model.script((output, END_OF_TURN))
                self.assertEqual(self.translate(), [output])
                self.assertEqual(len(self.model.calls), 1)

    def test_a_source_of_one_paragraph_never_continues(self):
        self.model.script(("partial", END_OF_TURN))
        self.assertEqual(self.translate("x" * 520 + "\nanother line"), ["partial"])
        self.assertEqual(len(self.model.calls), 1)

    def test_the_next_round_starts_from_the_new_count_and_rounds_are_bounded(self):
        source = "\n\n".join((FIRST, SECOND, THIRD, FOURTH))
        self.model.script(("uno", END_OF_TURN), ("dos", EOS), ("tres", EOS), ("unused", EOS))
        self.assertEqual(self.translate(source), ["uno\n\ndos\n\ntres"])
        self.assertEqual(len(self.model.calls), 3)
        self.assertEqual([request["text"] for request in self.requests()[1:]],
                         [f"{SECOND}\n\n{THIRD}\n\n{FOURTH}", f"{THIRD}\n\n{FOURTH}"])

    def test_a_round_that_adds_nothing_keeps_the_earlier_text(self):
        for label, response in (("error", RuntimeError("synthetic")), ("repeat", ("uno", EOS))):
            with self.subTest(label=label):
                self.model.calls.clear()
                first = "uno: a distinctive first paragraph that is long enough to be a duplicate"
                if label == "repeat":
                    response = (first, EOS)
                self.model.script((first, END_OF_TURN), response)
                self.assertEqual(self.translate(), [first])
                self.assertEqual(len(self.model.calls), 2)

    def test_auto_detect_resolves_the_source_from_the_original_input_only(self):
        detect = Mock(return_value="de")
        text_inputs = sys.modules[self.module.__name__.replace("nodes.translate_node", "utils.text_inputs")]
        self.model.script(("uno", END_OF_TURN), ("dos\n\ntres", EOS))
        with patch.object(self.module, "detect_source_lang_code", detect), \
                patch.object(text_inputs, "detect_source_lang_code", detect):
            self.translate(source_language="Auto Detect")
        self.assertEqual({call.args[0] for call in detect.call_args_list}, {SOURCE})
        self.assertEqual([request["source_lang_code"] for request in self.requests()], ["de", "de"])


if __name__ == "__main__":
    unittest.main()
