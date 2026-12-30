"""The plain prompt must open a model turn, with one BOS, also after truncation."""

import io
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from support.pipeline_fakes import EOS, END_OF_TURN, Processor, ScriptedModel, TokenBatch, pipeline_dependencies
from support.repository_modules import REPOSITORY_ROOT, repository_importer


OPENING = "<start_of_turn>user\n"
CLOSING = "<end_of_turn>\n<start_of_turn>model\n"
SPECIAL = {"<bos>": 1, "<start_of_turn>": 2, "<end_of_turn>": 3}
BOS = SPECIAL["<bos>"]


def encode(text):
    pieces = re.findall(r"<bos>|<start_of_turn>|<end_of_turn>|.", text, re.S)
    return [SPECIAL.get(piece, ord(piece[0]) + 1000) for piece in pieces]


class MarkedTokenizer:
    """Adds BOS like the real tokenizer; each turn marker is one token."""

    bos_token = "<bos>"
    truncation_side = "left"

    def __call__(self, text, *, return_tensors=None, add_special_tokens=True, truncation=False, max_length=None):
        ids = ([BOS] if add_special_tokens else []) + encode(text)
        if truncation:
            ids = ids[:max_length] if self.truncation_side == "right" else ids[-max_length:]
        return {"input_ids": TokenBatch(ids) if return_tensors == "pt" else ids}


class TemplatedTokenizer(MarkedTokenizer):
    """A tokenizer whose chat template renders a string that already starts with BOS."""

    chat_template = "synthetic"
    rendered = "<bos>" + OPENING + "rendered request" + CLOSING

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return self.rendered


class PlainPromptTests(unittest.TestCase):
    def setUp(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        dependencies = pipeline_dependencies(root, Mock(side_effect=AssertionError("unexpected model load")))
        self.enterContext(patch.dict(sys.modules, dependencies))
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        load = repository_importer(self)
        self.module = load("nodes.translate_node")
        self.text_inputs = load("utils.text_inputs")
        self.node_inputs = load("utils.node_inputs")
        self.prompts = load("utils.prompt_builder")

    def prepare(self, tokenizer, text="Good morning.", **options):
        defaults = {name: default for name, default, _ in self.node_inputs._FIELD_RULES}
        values = {**defaults, "text": text, "prompt_mode": "plain", "debug": False, **options}
        request = next(self.node_inputs.normalize_requests(values))
        return self.text_inputs.prepare_text_inputs(object(), tokenizer, request, text, "en", "fr")

    def full_ids(self, text):
        return [BOS, *encode(OPENING + self.prompts.build_plain_prompt(text, "fr", "en") + CLOSING)]

    def test_the_plain_prompt_is_one_user_turn_and_an_open_model_turn(self):
        prepared = self.prepare(MarkedTokenizer())
        self.assertEqual(list(prepared.inputs["input_ids"][0]), self.full_ids("Good morning."))
        self.assertNotIn("<start_of_turn>", self.prompts.build_plain_prompt("x", "fr", "en"))

    def test_a_rendered_template_gets_no_second_bos(self):
        tokenizer = TemplatedTokenizer()
        for options in ({"truncate_input": True}, {"truncate_input": False}):
            with self.subTest(**options):
                prepared = self.prepare(tokenizer, prompt_mode="auto", **options)
                self.assertEqual(list(prepared.inputs["input_ids"][0]), encode(tokenizer.rendered))

    def test_truncation_keeps_the_closing_part_and_the_start(self):
        for text, limits in (("Good morning.", (-1, 0, 1)), ("word " * 600, (-1000,))):
            full, tail = self.full_ids(text), encode(CLOSING)
            for offset in limits:
                with self.subTest(length=len(full), offset=offset):
                    self.output.truncate(0)
                    tokenizer, limit = MarkedTokenizer(), len(full) + offset
                    prepared = self.prepare(tokenizer, text, max_input_tokens=limit)
                    ids = list(prepared.inputs["input_ids"][0])
                    expected = full if offset >= 0 else full[: limit - len(tail)] + tail
                    self.assertEqual(ids, expected)
                    self.assertLessEqual(len(ids), limit)
                    self.assertEqual(prepared.actual_tokens, len(ids))
                    self.assertEqual(prepared.raw_tokens > prepared.actual_tokens, offset < 0)
                    self.assertEqual("Input was truncated" in self.output.getvalue(), offset < 0)
                    self.assertEqual(tokenizer.truncation_side, "left")

    def test_a_limit_below_the_closing_part_keeps_it(self):
        tail = encode(CLOSING)
        prepared = self.prepare(MarkedTokenizer(), max_input_tokens=3)
        self.assertEqual(list(prepared.inputs["input_ids"][0]), [BOS, *tail])
        self.assertGreater(prepared.raw_tokens, prepared.actual_tokens)

    def test_without_truncation_nothing_is_cut(self):
        prepared = self.prepare(MarkedTokenizer(), max_input_tokens=3, truncate_input=False)
        self.assertEqual(list(prepared.inputs["input_ids"][0]), self.full_ids("Good morning."))


class PlainRouteTests(unittest.TestCase):
    def setUp(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        dependencies = pipeline_dependencies(root, Mock(side_effect=AssertionError("unexpected model load")))
        self.enterContext(patch.dict(sys.modules, dependencies))
        self.enterContext(redirect_stdout(io.StringIO()))
        module = repository_importer(self)("nodes.translate_node")
        self.node = module.TranslateGemmaNode()
        self.processor, self.model = Processor(), ScriptedModel(lambda: None)
        self.enterContext(patch.object(module, "load_model", return_value=(self.model, self.processor)))

    def sent_prompts(self, **options):
        defaults = {"target_language": "French", "source_language": "English", "device": "cpu"}
        self.node.translate("Good morning.", model_size="4B", **(defaults | options))
        return [text for text, *_ in self.processor.tokenizer.plain_calls]

    def assert_one_open_turn(self, prompts):
        prompt, = prompts
        self.assertTrue(prompt.startswith(OPENING + "You are a professional English (en) to French (fr)"), prompt)
        self.assertTrue(prompt.endswith("Good morning." + CLOSING), prompt)
        self.assertEqual((prompt.count("<start_of_turn>"), prompt.count("<end_of_turn>")), (2, 1))

    def test_plain_mode(self):
        self.model.script(("ok", EOS))
        self.assert_one_open_turn(self.sent_prompts(prompt_mode="plain"))

    def test_the_last_retry_after_an_empty_output(self):
        self.model.script(("", END_OF_TURN), ("", END_OF_TURN), ("ok", EOS))
        self.assert_one_open_turn(self.sent_prompts())

    def test_no_usable_template(self):
        self.processor.template_failure = ValueError("synthetic")
        self.model.script(("ok", EOS))
        self.assert_one_open_turn(self.sent_prompts())


if __name__ == "__main__":
    unittest.main()
