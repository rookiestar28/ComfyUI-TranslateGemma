import ast
import io
import os
import socket
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from support.pipeline_fakes import END_OF_TURN, EOS, ImageStub, Processor, ScriptedModel, pipeline_dependencies
from support.repository_modules import REPOSITORY_ROOT, repository_importer


EMPTY_TEXT = (
    "[Error: Model returned empty output. "
    "Try increasing max_new_tokens or switching prompt_mode.]"
)
EMPTY_STRUCTURED = (
    "[Error: Model returned empty output in structured mode. "
    "Try prompt_mode=plain or prompt_mode=auto.]"
)
EMPTY_IMAGE = (
    "[Error: Image translation returned empty output. "
    "Try setting an explicit source_language, enabling image_two_pass, "
    "or increasing max_new_tokens.]"
)
PIXEL = [[[0, 0, 0]]]


class NodePipelineTests(unittest.TestCase):
    def setUp(self):
        scratch_parent = REPOSITORY_ROOT / ".tmp"
        if scratch_parent.resolve() != scratch_parent:
            self.fail("test scratch directory must not be redirected")
        scratch_parent.mkdir(exist_ok=True)
        self.scratch = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch_parent)))
        self.enterContext(redirect_stdout(io.StringIO()))
        env = {key: value for key, value in os.environ.items() if not key.startswith("TRANSLATEGEMMA_")}
        env.update(HF_HOME=str(self.scratch), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.network_guard = Mock(side_effect=AssertionError("network access is forbidden"))
        self.enterContext(patch.object(socket.socket, "connect", self.network_guard))
        self.enterContext(patch.object(socket.socket, "connect_ex", self.network_guard))
        self.download_guard = Mock(side_effect=AssertionError("model download is forbidden"))
        self.dependencies = pipeline_dependencies(self.scratch, self.download_guard)
        self.enterContext(patch.dict(sys.modules, self.dependencies))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.scratch)))
        load = repository_importer(self)
        self.loader = load("utils.model_loader")
        self.module = load("nodes.translate_node")
        self.node = self.module.TranslateGemmaNode()
        self.enterContext(patch.object(self.node, "_comfy_image_to_pil", return_value=ImageStub()))
        self.processor = Processor()
        self.lock_observations = []
        self.model = ScriptedModel(
            lambda: self.lock_observations.append(self.loader._MODEL_CACHE_LOCK._is_owned())
        )
        self.model_load = self.enterContext(patch.object(self.module, "load_model", side_effect=self.load_fake))
        self.unload = self.enterContext(
            patch.object(self.module, "unload_current_model", wraps=self.loader.unload_current_model)
        )

    def tearDown(self):
        self.network_guard.assert_not_called()
        self.download_guard.assert_not_called()

    def load_fake(self, model_size, *, quantization, device_override):
        self.loader._current_model_key = (model_size, quantization, None, device_override)
        self.loader._current_model = (self.model, self.processor)
        return self.loader._current_model

    def translate(self, text="fixture", **options):
        defaults = {"target_language": "French", "source_language": "English", "device": "cpu"}
        return self.node.translate(text, model_size="4B", **(defaults | options))[0]

    def test_imports_use_shared_fake_dependencies_and_release_package(self):
        self.assertIs(self.loader.torch, self.dependencies["torch"])
        self.assertIs(self.module.torch, self.dependencies["torch"])
        self.assertIs(self.loader.AutoTokenizer, self.dependencies["transformers"].AutoTokenizer)
        self.assertIs(self.module.serialized_model_access, self.loader.serialized_model_access)
        case = unittest.TestCase()
        importer = repository_importer(case)
        try:
            module = importer("utils.truncation_compat")
            prefix = module.__name__.split(".")[0]
            self.assertIn(f"{prefix}.utils.runtime_constants", sys.modules)
        finally:
            case.doCleanups()
        self.assertFalse(any(name == prefix or name.startswith(f"{prefix}.") for name in sys.modules))

    def test_batch_scalar_repeat_last_alias_and_empty_external(self):
        fake = Mock(side_effect=[("one",), ("two",), ("three",), ("four",)])
        with patch.object(self.node, "_translate_one", fake):
            self.assertEqual(self.translate("scalar"), ["one"])
            result = self.translate(
                ["a", "b"], target_language=["French", "German", "Italian"],
                external_text=[], long_text_strategy=["auto_continue"],
            )
        self.assertEqual(result, ["two", "three", "four"])
        scalar, *batch = [call.kwargs for call in fake.call_args_list]
        self.assertEqual((scalar["text"], scalar["external_text"], scalar["long_text_strategy"]),
                         ("scalar", None, "disable"))
        self.assertEqual([call["text"] for call in batch], ["a", "b", "b"])
        self.assertEqual([call["target_language"] for call in batch], ["French", "German", "Italian"])
        self.assertEqual([call["external_text"] for call in batch], ["", "", ""])
        self.assertEqual([call["long_text_strategy"] for call in batch], ["auto-continue"] * 3)
        self.assertEqual(self.translate(external_text=[]), [""])
        self.model_load.assert_not_called()

    def test_structured_success_and_wrapper_survives_source_truncation(self):
        self.model.script(("full", EOS), ("short", EOS))
        self.assertEqual(self.translate(prompt_mode="structured"), ["full"])
        self.assertEqual(self.processor.calls[-1][1]["text"], "fixture")
        self.assertEqual(self.translate("source text too long", prompt_mode="structured", max_input_tokens=8),
                         ["short"])
        self.assertEqual(self.processor.calls[-1][1]["text"], "sourc")
        self.assertEqual(self.model.calls[-1]["input_ids"].shape, (1, 8))
        self.assertEqual(self.processor.tokenizer.plain_calls, [])

    def test_missing_structured_wrapper_falls_back_to_plain_in_auto(self):
        self.processor.has_wrapper = False
        self.model.script(("fallback", EOS))
        self.assertEqual(self.translate("source text too long", max_input_tokens=8), ["fallback"])
        self.assertTrue(self.processor.tokenizer.plain_calls)
        self.assertEqual(self.processor.tokenizer.truncation_side, "left")

    def test_missing_structured_wrapper_raises_in_strict_mode(self):
        self.processor.has_wrapper = False
        with self.assertRaises(self.module.StructuredTruncationError) as raised:
            self.translate("source text too long", max_input_tokens=8, prompt_mode="structured")
        self.assertEqual(
            str(raised.exception),
            "Structured truncation removed the required generation wrapper. "
            "Increase max_input_tokens, disable truncation, or use prompt_mode=plain.",
        )
        self.assertEqual(self.model.calls, [])

    def test_structured_template_failure_reports_exact_message(self):
        self.processor.template_failure = ValueError("template sentinel")
        with self.assertRaises(RuntimeError) as raised:
            self.translate(prompt_mode="structured")
        self.assertEqual(str(raised.exception),
                         "Structured mode requested but processor.apply_chat_template failed.")
        self.assertEqual(str(raised.exception.__cause__), "template sentinel")

    def test_plain_mode_resolves_auto_input_and_output_budgets(self):
        self.model.script(("plain", EOS))
        self.assertEqual(self.translate(prompt_mode="plain", max_input_tokens=0, max_new_tokens=0), ["plain"])
        self.assertEqual(self.processor.calls, [])
        _, truncate, maximum, side = self.processor.tokenizer.plain_calls[0]
        self.assertEqual((truncate, maximum, side), (True, 3071, "right"))
        self.assertEqual(self.model.calls[0]["max_new_tokens"], 505)

    def test_short_input_generation_limit_applies_heuristic_cap(self):
        self.model.script(("capped", EOS))
        self.assertEqual(self.translate("short", max_new_tokens=900), ["capped"])
        self.assertEqual(self.model.calls[0]["max_new_tokens"], 80)

    def test_input_too_long_preserves_error_and_does_not_generate(self):
        self.processor.tokenizer.model_max_length = 128
        self.assertEqual(
            self.translate("x" * 128, truncate_input=False),
            ["[Error: Input too long - 131 tokens exceeds context limit]"],
        )
        self.assertEqual(self.model.calls, [])

    def test_empty_auto_output_relaxes_eot_then_uses_plain_then_reports_error(self):
        self.model.script(("", END_OF_TURN), ("", END_OF_TURN), ("", EOS))
        self.assertEqual(self.translate(), [EMPTY_TEXT])
        self.assertEqual(len(self.model.calls), 3)
        ordinary, relaxed, plain = self.model.calls
        self.assertEqual([call["eos_token_id"] for call in (ordinary, relaxed, plain)],
                         [[EOS, END_OF_TURN], EOS, [EOS, END_OF_TURN]])
        self.assertEqual([len(call["stopping_criteria"]) for call in (ordinary, relaxed, plain)],
                         [1, 2, 1])
        self.assertTrue(self.processor.tokenizer.plain_calls)

    def test_empty_structured_output_keeps_its_error_and_does_not_retry(self):
        self.model.script(("", END_OF_TURN))
        self.assertEqual(self.translate(prompt_mode="structured"), [EMPTY_STRUCTURED])
        self.assertEqual(len(self.model.calls), 1)

    def test_segmented_preserves_separators_and_original_failed_paragraph(self):
        self.model.script(("translated first", EOS), ("", END_OF_TURN))
        self.assertEqual(
            self.translate("first\r\n  \r\nsecond", long_text_strategy="segmented", prompt_mode="structured"),
            ["translated first\r\n  \r\nsecond"],
        )

    def test_auto_continue_only_on_long_untruncated_end_of_turn(self):
        continuation = Mock(return_value="continued")
        with patch.object(self.node, "_auto_continue_translate", continuation):
            self.model.script(("partial", END_OF_TURN), ("short", END_OF_TURN),
                              ("eos", EOS), ("trimmed", END_OF_TURN))
            self.assertEqual(self.translate("x" * 520, long_text_strategy="auto-continue"), ["continued"])
            self.assertEqual(self.translate("short", long_text_strategy="auto-continue"), ["short"])
            self.assertEqual(self.translate("x" * 520, long_text_strategy="auto-continue"), ["eos"])
            self.assertEqual(self.translate("x" * 650, max_input_tokens=550, long_text_strategy="auto-continue"),
                             ["trimmed"])
        continuation.assert_called_once()
        self.assertEqual(continuation.call_args.kwargs["actual_input_tokens"], 523)

    def test_auto_continue_trims_overlap_in_the_returned_translation(self):
        overlap = "a distinctive overlapping sentence with several extra words"
        original = f"First section: {overlap}"
        new_text = "and enough new material to keep the continuation distinct from the prior paragraph."
        self.model.script((original, END_OF_TURN), (f"{overlap} {new_text}", EOS), ("", EOS))
        self.assertEqual(self.translate("x" * 520, long_text_strategy="auto-continue"),
                         [f"{original} {new_text}"])

    def test_empty_retry_preserves_auto_continue_strategy(self):
        self.model.script(("", END_OF_TURN), ("partial", END_OF_TURN))
        with patch.object(self.node, "_auto_continue_translate", return_value="continued") as continuation:
            result = self.translate("x" * 520, long_text_strategy="auto-continue")
        self.assertEqual(result, ["continued"], "relaxed empty-output retry lost auto-continue")
        continuation.assert_called_once()
        self.assertEqual([call["eos_token_id"] for call in self.model.calls], [[EOS, END_OF_TURN], EOS])
        self.assertEqual(self.processor.tokenizer.plain_calls, [])

    def test_plain_retry_preserves_auto_continue_strategy(self):
        self.model.script(("", END_OF_TURN), ("", END_OF_TURN), ("partial", END_OF_TURN))
        with patch.object(self.node, "_auto_continue_translate", return_value="continued") as continuation:
            result = self.translate("x" * 520, long_text_strategy="auto-continue")
        self.assertEqual(result, ["continued"], "plain empty-output retry lost auto-continue")
        continuation.assert_called_once()
        self.assertEqual([call["eos_token_id"] for call in self.model.calls], [[EOS, END_OF_TURN], EOS,
                                                                           [EOS, END_OF_TURN]])
        self.assertEqual(len(self.processor.tokenizer.plain_calls), 1)

    def test_image_auto_detect_reports_exact_error_without_loading(self):
        self.assertEqual(
            self.translate(image=PIXEL, source_language="Auto Detect"),
            ["[Error: Image translation requires an explicit source_language. "
             "Auto Detect is not supported by the official TranslateGemma chat template.]"],
        )
        self.model_load.assert_not_called()

    def test_image_message_fallbacks_and_minimum_input_budget(self):
        modes = ("memory", "inline", "url")
        for index, mode in enumerate(modes):
            with self.subTest(mode=mode):
                self.processor.calls.clear()
                self.processor.image_modes = {mode}
                self.model.script(("image translation", EOS))
                self.assertEqual(self.translate(image=PIXEL, image_two_pass=False,
                                                image_resize_mode="processor", max_input_tokens=32),
                                 ["image translation"])
                self.assertEqual([call[0] for call in self.processor.calls], list(modes[:index + 1]))
                _, content, max_length = self.processor.calls[-1]
                self.assertEqual((content["source_lang_code"], content["target_lang_code"], max_length),
                                 ("en", "fr", 2048))
                if mode == "url":
                    temporary_image = Path(content["url"])
                    self.assertTrue(temporary_image.is_relative_to(self.scratch))
                    self.assertFalse(temporary_image.exists())

    def test_image_two_pass_routes_extracted_text_through_text_translation(self):
        self.model.script(("extracted", EOS), ("translated", EOS))
        self.assertEqual(self.translate(image=PIXEL, image_resize_mode="processor"), ["translated"])
        self.assertEqual(self.processor.calls[0][1]["target_lang_code"], "en")
        self.assertEqual(self.processor.calls[-1][1]["text"], "extracted")
        self.assertEqual(self.processor.calls[-1][1]["target_lang_code"], "fr")

    def test_image_empty_output_relaxes_eot_before_reporting_error(self):
        self.model.script(("", END_OF_TURN), ("", END_OF_TURN))
        self.assertEqual(self.translate(image=PIXEL, image_resize_mode="processor"), [EMPTY_IMAGE])
        self.assertEqual([call["eos_token_id"] for call in self.model.calls], [[EOS, END_OF_TURN], EOS])

    def test_image_input_too_long_preserves_error(self):
        self.processor.tokenizer.model_max_length = 16
        self.assertEqual(
            self.translate(image=PIXEL, image_resize_mode="processor", truncate_input=False),
            ["[Error: Input too long - 32 tokens exceeds context limit]"],
        )
        self.assertEqual(self.model.calls, [])

    def test_image_capability_and_template_failures_preserve_wrapped_prefixes(self):
        processor = self.processor
        self.processor = processor.tokenizer
        with self.assertRaisesRegex(RuntimeError, "^Image translation failed: Image translation requires "
                                                 r"processor\.apply_chat_template, which is missing\."):
            self.translate(image=PIXEL, image_resize_mode="processor")
        self.processor = processor
        processor.image_modes = set()
        with self.assertRaisesRegex(RuntimeError, "^Image translation failed: "
                                                 r"processor\.apply_chat_template failed for image translation\."):
            self.translate(image=PIXEL, image_resize_mode="processor")
        self.assertEqual(self.unload.call_count, 2)

    def test_conversion_errors_are_exact_and_never_load_the_model(self):
        options = {"chinese_conversion_only": True}
        self.assertEqual(self.translate(image=PIXEL, **options),
                         ["[Error: chinese_conversion_only mode is text-only. "
                          "Disconnect the image input to use conversion-only mode, "
                          "or disable chinese_conversion_only for image translation.]"])
        with patch.object(self.module, "infer_chinese_variant", return_value=None):
            self.assertEqual(self.translate(**options),
                             ["[Error: Input variant ambiguous. Cannot determine if text is "
                              "Simplified or Traditional Chinese.\n"
                              "Select chinese_conversion_direction='to_traditional' or 'to_simplified' "
                              "to force direction.]"])
        with patch.object(self.module, "infer_chinese_variant", side_effect=ImportError("inference sentinel")):
            self.assertEqual(self.translate(**options), ["[Error: inference sentinel]"])
        self.assertEqual(self.translate(chinese_conversion_direction="unknown", **options),
                         ["[Error: Invalid chinese_conversion_direction='unknown'. "
                          "Expected 'auto_flip', 'to_traditional', or 'to_simplified'.]"])
        for error_type, expected in (
            (ImportError, "[Error: conversion sentinel]"), (ValueError, "[Error: conversion sentinel]"),
            (RuntimeError, "[Error: Chinese conversion failed: conversion sentinel]"),
        ):
            with self.subTest(error_type=error_type), patch.object(
                self.module, "convert_chinese_variants", side_effect=error_type("conversion sentinel")
            ):
                self.assertEqual(self.translate(chinese_conversion_direction="to_traditional", **options),
                                 [expected])
        self.model_load.assert_not_called()

    def test_inference_exception_evicts_cached_model_with_lock_held(self):
        self.model.script(OSError("inference sentinel"))
        with self.assertRaisesRegex(RuntimeError, r"^Translation failed: inference sentinel\n\[Context\]"):
            self.translate(keep_model_loaded=True)
        self.assertEqual(self.lock_observations, [True])
        self.unload.assert_called_once_with()
        self.assertIsNone(self.loader._current_model)
        self.assertIsNone(self.loader._current_model_key)

    def test_success_keeps_or_unloads_model_as_requested(self):
        self.model.script(("kept", EOS), ("released", EOS))
        self.assertEqual(self.translate(), ["kept"])
        self.assertIs(self.loader._current_model[0], self.model)
        self.unload.assert_not_called()
        self.assertEqual(self.translate(keep_model_loaded=False), ["released"])
        self.assertEqual(self.lock_observations, [True, True])
        self.unload.assert_called_once_with()
        self.assertIsNone(self.loader._current_model)


class RetrySignatureTests(unittest.TestCase):
    def setUp(self):
        source = (REPOSITORY_ROOT / "nodes" / "translate_node.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.method, = (
            method for node in tree.body if isinstance(node, ast.ClassDef)
            for method in node.body if isinstance(method, ast.FunctionDef) and method.name == "_translate_one"
        )
        self.retries = []
        pending = list(reversed(self.method.body))
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
                    and node.func.attr == self.method.name):
                self.retries.append(node)
            pending.extend(reversed(list(ast.iter_child_nodes(node))))
        self.assertEqual(len(self.retries), 2)

    def missing_inputs(self, call):
        signature = self.method.args
        required = {arg.arg for arg in (*signature.posonlyargs, *signature.args, *signature.kwonlyargs)}
        required.difference_update(("self", "_retry_plain_on_empty", "_eot_relaxed_retry"))
        return required.difference(keyword.arg for keyword in call.keywords)

    def test_recursive_retry_forwards_user_inputs(self):
        for call in self.retries:
            with self.subTest(line=call.lineno):
                self.assertEqual(call.args, [], "Retry inputs must be explicit keywords")
                self.assertNotIn(None, [keyword.arg for keyword in call.keywords])
                self.assertEqual(self.missing_inputs(call), set())

    def test_signature_guard_reports_omitted_non_strategy_input(self):
        call = self.retries[0]
        original = self.missing_inputs(call)
        self.assertNotIn("target_language", original)
        call.keywords = [keyword for keyword in call.keywords if keyword.arg != "target_language"]
        self.assertEqual(self.missing_inputs(call) - original, {"target_language"})
