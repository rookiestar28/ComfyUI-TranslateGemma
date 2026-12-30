"""Cancel in the host must stop a running translation and everything after it."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from support.pipeline_fakes import (
    END_OF_TURN, EOS, ImageStub, Processor, ScriptedModel, TokenRow, encode, pipeline_dependencies,
)
from support.repository_modules import REPOSITORY_ROOT, repository_importer


class Interrupted(Exception):
    """The interrupt of older hosts."""


class BaseInterrupted(BaseException):
    """The interrupt of current hosts."""


INTERRUPT_FORMS = (Interrupted, BaseInterrupted)
PIXEL = [[[0, 0, 0]]]


class Host:
    """The interrupt half of comfy.model_management: the flag is cleared when it is raised."""

    def __init__(self, management, kind):
        self.pressed = False
        self.raised = []
        self.kind = kind
        management.InterruptProcessingException = kind
        management.throw_exception_if_processing_interrupted = self.check

    def check(self):
        if self.pressed:
            self.pressed = False
            self.raised.append(self.kind())
            raise self.raised[-1]


class Token:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Matches:
    def __init__(self, flags):
        self.flags = flags

    def all(self):
        return Token(all(self.flags))


class Ids:
    """The part of a token tensor that the stopping criteria read."""

    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values),)

    def numel(self):
        return len(self.values)

    def dim(self):
        return 1

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Ids(self.values[index])
        return Token(self.values[index])

    def __eq__(self, other):
        return Matches([value == other.value for value in self.values])


class SteppingModel(ScriptedModel):
    """Generate one token at a time and ask the stopping criteria after each, like the real loop."""

    def __init__(self):
        super().__init__(lambda: None)
        self.steps = []
        self.press = lambda call: None

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        self.press(len(self.calls))
        suffix, terminator = self.responses.popleft()
        ids = [*kwargs["input_ids"][0]]
        self.steps.append(0)
        for token in (*encode(suffix), terminator):
            ids.append(token)
            self.steps[-1] += 1
            stops = [criterion(Ids(ids), None) for criterion in kwargs.get("stopping_criteria", [])]
            if any(stops):
                break
        return [TokenRow(ids)]


class Frames:
    def __init__(self, count):
        self.shape = (count, 1, 1, 3)

    def __getitem__(self, index):
        return Frames(len(range(self.shape[0])[index]))


class HostInterruptTests(unittest.TestCase):
    def setUp(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        self.dependencies = pipeline_dependencies(
            self.root, Mock(side_effect=AssertionError("unexpected model load"))
        )
        self.enterContext(patch.dict(sys.modules, self.dependencies))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.root)))
        self.enterContext(redirect_stdout(io.StringIO()))
        load = repository_importer(self)
        self.module = load("nodes.translate_node")
        self.generation = load("utils.generation")
        self.node = self.module.TranslateGemmaNode()
        self.enterContext(patch.object(self.node, "_comfy_image_to_pil", return_value=ImageStub()))
        self.processor = Processor()
        self.model = SteppingModel()
        self.enterContext(patch.object(self.module, "load_model", return_value=(self.model, self.processor)))
        self.unload = self.enterContext(patch.object(self.module, "unload_current_model"))

    def host(self, kind=BaseInterrupted):
        return Host(self.dependencies["comfy.model_management"], kind)

    def translate(self, text="fixture", **options):
        defaults = {"target_language": "French", "source_language": "English", "device": "cpu"}
        return self.node.translate(text, model_size="4B", **(defaults | options))[0]

    def interrupted_run(self, at_call, responses, expected_calls, text="fixture", **options):
        for kind in INTERRUPT_FORMS:
            with self.subTest(base=kind.__bases__[0].__name__):
                host = self.host(kind)
                self.model.calls.clear()
                self.model.steps.clear()
                self.model.responses.clear()
                self.model.script(*responses)
                self.unload.reset_mock()

                def press(call, host=host):
                    if call == at_call:
                        host.pressed = True

                self.model.press = press
                with self.assertRaises(kind) as raised:
                    self.translate(text, **options)
                self.assertEqual(host.raised, [raised.exception])
                self.assertEqual(len(self.model.calls), expected_calls)
                self.assertEqual(self.model.steps[-1], 1, "the run must stop at the next token")
                self.unload.assert_not_called()

    def test_text_generation_stops_at_the_next_token(self):
        self.interrupted_run(1, [("translated", EOS)], 1)

    def test_later_list_entries_do_not_start(self):
        self.interrupted_run(1, [("one", EOS), ("two", EOS)], 1, text=["first", "second"])

    def test_image_pass_one_stops_before_pass_two(self):
        self.interrupted_run(1, [("extracted", EOS), ("translated", EOS)], 1,
                             image=PIXEL, image_resize_mode="processor")

    def test_image_pass_two_stops(self):
        self.interrupted_run(2, [("extracted", EOS), ("translated", EOS)], 2,
                             image=PIXEL, image_resize_mode="processor")

    def test_later_frames_do_not_start(self):
        self.interrupted_run(1, [("one", EOS), ("two", EOS)], 1,
                             image=Frames(2), image_resize_mode="processor", image_two_pass=False)

    def test_later_paragraphs_do_not_start(self):
        self.interrupted_run(2, [("uno", EOS), ("dos", EOS), ("tres", EOS)], 2,
                             text="first\n\nsecond\n\nthird", long_text_strategy="segmented")

    def test_an_auto_continue_round_stops_and_no_further_round_starts(self):
        self.interrupted_run(2, [("partial", END_OF_TURN), ("more", EOS), ("unused", EOS)], 2,
                             text="x" * 520 + "\n\nsecond", long_text_strategy="auto-continue")

    def test_keep_model_loaded_false_still_unloads_and_removes_the_temporary_image(self):
        self.processor.image_modes = {"url"}
        for kind in INTERRUPT_FORMS:
            with self.subTest(base=kind.__bases__[0].__name__):
                host = self.host(kind)
                self.unload.reset_mock()
                self.model.calls.clear()
                self.model.responses.clear()
                self.model.script(("extracted", EOS), ("translated", EOS))

                def press(_call, host=host):
                    host.pressed = True

                self.model.press = press
                with self.assertRaises(kind):
                    self.translate(image=PIXEL, image_resize_mode="processor", keep_model_loaded=False)
                self.unload.assert_called()
                self.assertEqual(list(self.root.rglob("*.png")), [])

    def test_without_a_press_every_criterion_still_works(self):
        self.host()
        self.model.script(("a" * 80, EOS))
        result, = self.translate("x" * 200)
        self.assertEqual(self.model.steps, [32], "the repeat guard stops a looping output")
        self.assertEqual(result, "a" * 32)
        self.model.steps.clear()
        self.model.script(("", END_OF_TURN), ("long enough text", END_OF_TURN))
        self.assertEqual(self.translate("x" * 200), ["long enough text"])
        self.assertEqual(len(self.model.steps), 2)

    def test_a_host_without_the_check_adds_no_criterion(self):
        for present in (True, False):
            with self.subTest(management_module=present):
                if not present:
                    sys.modules.pop("comfy.model_management")
                    del sys.modules["comfy"].model_management
                self.model.calls.clear()
                self.model.script(("plain", EOS))
                self.assertEqual(self.translate(), ["plain"])
                self.assertEqual(len(self.model.calls[0]["stopping_criteria"]), 1)


if __name__ == "__main__":
    unittest.main()
