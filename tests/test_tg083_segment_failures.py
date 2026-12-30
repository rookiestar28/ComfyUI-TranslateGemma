"""Segmented mode must never put error text into a translation."""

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


SENTINEL = "synthetic-private-sentinel"
PARAGRAPH_SENTINEL = "synthetic-private-paragraph"


class Interrupted(Exception):
    """The interrupt of older hosts."""


class BaseInterrupted(BaseException):
    """The interrupt of current hosts."""


INTERRUPT_FORMS = (Interrupted, BaseInterrupted)


class SegmentFailureTests(unittest.TestCase):
    def setUp(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        dependencies = pipeline_dependencies(root, Mock(side_effect=AssertionError("unexpected model load")))
        self.enterContext(patch.dict(sys.modules, dependencies))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        load = repository_importer(self)
        self.loader = load("utils.model_loader")
        module = load("nodes.translate_node")
        self.node = module.TranslateGemmaNode()
        self.model = ScriptedModel(lambda: None)
        self.load_model = self.enterContext(
            patch.object(module, "load_model", return_value=(self.model, Processor()))
        )
        self.output = io.StringIO()

    def translate(self, text):
        with redirect_stdout(self.output):
            return self.node.translate(
                text, target_language="French", source_language="English", model_size="4B",
                device="cpu", long_text_strategy="segmented", prompt_mode="structured",
            )[0]

    def warnings(self):
        return [line for line in self.output.getvalue().splitlines() if "segmented paragraphs failed" in line]

    def test_one_failed_paragraph_keeps_its_text_and_is_reported_once(self):
        self.model.script(("uno", EOS), RuntimeError(SENTINEL), ("tres", EOS))
        result = self.translate(f"first\r\n\r\n{PARAGRAPH_SENTINEL}\n \nthird")
        self.assertEqual(result, [f"uno\r\n\r\n{PARAGRAPH_SENTINEL}\n \ntres"])
        self.assertNotIn(SENTINEL, result[0])
        warning, = self.warnings()
        self.assertIn("1 of 3", warning)
        self.assertIn("RuntimeError", warning)
        self.assertNotIn(SENTINEL, warning)
        self.assertNotIn(PARAGRAPH_SENTINEL, warning)

    def test_an_error_result_keeps_the_original_paragraph_and_counts(self):
        self.model.script(("uno", EOS), ("", END_OF_TURN))
        self.assertEqual(self.translate("first\n\nsecond"), ["uno\n\nsecond"])
        warning, = self.warnings()
        self.assertIn("1 of 2", warning)

    def test_all_paragraphs_raising_raises_the_last_exception(self):
        self.model.script(RuntimeError("first-failure"), RuntimeError("last-failure"))
        with self.assertRaisesRegex(RuntimeError, "last-failure"):
            self.translate("first\n\nsecond")
        self.assertEqual(len(self.model.calls), 2)

    def test_all_paragraphs_returning_errors_returns_the_error_text(self):
        self.model.script(("", END_OF_TURN), ("", END_OF_TURN))
        result, = self.translate("first\n\nsecond")
        self.assertTrue(result.startswith("[Error: Model returned empty output in structured mode."))

    def test_a_raised_failure_wins_over_an_error_result_when_all_fail(self):
        self.model.script(RuntimeError("raised-failure"), ("", END_OF_TURN))
        with self.assertRaisesRegex(RuntimeError, "raised-failure"):
            self.translate("first\n\nsecond")

    def test_a_load_failure_stops_after_the_first_paragraph(self):
        failure = self.loader._SafeModelLoadError("safe load message")
        self.load_model.side_effect = failure
        with self.assertRaises(self.loader._SafeModelLoadError) as raised:
            self.translate("first\n\nsecond\n\nthird")
        self.assertIs(raised.exception, failure)
        self.load_model.assert_called_once()

    def host_interrupt(self, kind):
        sys.modules["comfy.model_management"].InterruptProcessingException = kind

    def test_an_interrupt_is_passed_on(self):
        for kind in INTERRUPT_FORMS:
            with self.subTest(base=kind.__bases__[0].__name__):
                self.host_interrupt(kind)
                self.load_model.reset_mock()
                self.load_model.side_effect = kind()
                with self.assertRaises(kind):
                    self.translate("first\n\nsecond")
                self.load_model.assert_called_once()

    def test_an_interrupt_during_generation_is_passed_on(self):
        for kind in INTERRUPT_FORMS:
            with self.subTest(base=kind.__bases__[0].__name__):
                self.host_interrupt(kind)
                interrupt = kind()
                self.model.calls.clear()
                # Raised from the generation hook so a BaseException form is raised too.
                self.model.on_generate = Mock(side_effect=interrupt)
                with self.assertRaises(kind) as raised:
                    self.translate("first\n\nsecond")
                self.assertIs(raised.exception, interrupt)
                self.assertEqual(len(self.model.calls), 1)

    def test_a_host_without_the_interrupt_type_still_reports_failures(self):
        self.assertFalse(hasattr(sys.modules["comfy.model_management"], "InterruptProcessingException"))
        self.model.script(("uno", EOS), RuntimeError(SENTINEL))
        self.assertEqual(self.translate("first\n\nsecond"), ["uno\n\nsecond"])

    def test_successful_output_keeps_every_separator(self):
        self.model.script(("uno", EOS), ("dos", EOS))
        self.assertEqual(self.translate("first\r\n  \r\nsecond"), ["uno\r\n  \r\ndos"])
        self.assertEqual(self.warnings(), [])


if __name__ == "__main__":
    unittest.main()
