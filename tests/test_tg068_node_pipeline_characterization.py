import ast
import hashlib
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError, fields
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
        self.load_module = load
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
        scalar, *batch = [call.args[0] for call in fake.call_args_list]
        self.assertEqual((scalar.text, scalar.external_text, scalar.long_text_strategy),
                         ("scalar", None, "disable"))
        self.assertEqual([call.text for call in batch], ["a", "b", "b"])
        self.assertEqual([call.target_language for call in batch], ["French", "German", "Italian"])
        self.assertEqual([call.external_text for call in batch], ["", "", ""])
        self.assertEqual([call.long_text_strategy for call in batch], ["auto-continue"] * 3)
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
        error = self.load_module("utils.template_guard").StructuredTruncationError
        with self.assertRaises(error) as raised:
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


    def test_schema_snapshot_and_normalizer_defaults_match_item_entry(self):
        schema = self.node.INPUT_TYPES()
        serialized = json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertEqual(hashlib.sha256(serialized).hexdigest(),
                         "73cc6ba32af0ecce943aba5a5afff536b3c2615c359457c90eb82d2acd09aee6")  # pragma: allowlist secret
        module = self.load_module("utils.node_inputs")
        request = module.TranslationRequest()
        metadata = {**schema["required"], **schema["optional"]}
        self.assertEqual(set(metadata), {field.name for field in fields(request)})
        sockets = {name for name, (_, options) in metadata.items() if options.get("forceInput")}
        self.assertEqual(sockets, {"image", "external_text"})
        self.assertEqual(len(metadata) - len(sockets), 19)
        for name, (_, options) in metadata.items():
            with self.subTest(name=name):
                if name in sockets:
                    self.assertNotIn("default", options)
                    self.assertIsNone(getattr(request, name))
                else:
                    self.assertEqual(getattr(request, name), options["default"])
                    self.assertIs(type(getattr(request, name)), type(options["default"]))
        with self.assertRaises(FrozenInstanceError):
            request.target_language = "Italian"

    def test_generation_assembler_serves_both_paths_with_their_own_caps_and_stops(self):
        generation = self.load_module("utils.generation")
        self.model.script(("text", END_OF_TURN), ("extracted", EOS), ("translated", EOS))
        with (
            patch.dict(os.environ, TRANSLATEGEMMA_GENERATION_HEADROOM="512"),
            patch.object(generation, "assemble_generation_kwargs", wraps=generation.assemble_generation_kwargs) as assemble,
            patch.object(generation, "log_stop_reason", wraps=generation.log_stop_reason) as stop,
        ):
            self.assertEqual(self.translate("a" * 600, max_new_tokens=1024), ["text"])
            self.assertEqual(self.translate(image=PIXEL, image_resize_mode="processor", max_new_tokens=1024), ["translated"])
        self.assertEqual(assemble.call_count, 3)
        for call, model_kwargs in zip(assemble.call_args_list, self.model.calls, strict=True):
            inputs, tokenizer, prompt_len, max_new_tokens = call.args
            self.assertIs(tokenizer, self.processor.tokenizer)
            self.assertEqual(prompt_len, inputs["input_ids"].shape[1])
            self.assertIs(model_kwargs["input_ids"], inputs["input_ids"])
            self.assertEqual(model_kwargs["max_new_tokens"], max_new_tokens)
            self.assertEqual(model_kwargs["eos_token_id"], [EOS, END_OF_TURN])
            self.assertEqual(model_kwargs["pad_token_id"], EOS)
            self.assertTrue(model_kwargs["use_cache"])
            self.assertFalse(model_kwargs["do_sample"])
            self.assertTrue(model_kwargs["stopping_criteria"])
        self.assertEqual(self.model.calls[1]["max_new_tokens"], generation.IMAGE_EXTRACTION_MAX_TOKENS)
        self.assertEqual([call.args[0].stop_reason.value for call in stop.call_args_list],
                         ["end_of_turn", "eos_token", "eos_token"])

    def test_image_retry_and_pass_two_use_original_request_and_disable_continuation(self):
        self.model.script(("", END_OF_TURN), ("long" * 150, EOS), ("translated", END_OF_TURN))
        with (
            patch.object(self.node, "_translate_image", wraps=self.node._translate_image) as image_stage,
            patch.object(self.node, "_translate_one", wraps=self.node._translate_one) as text_stage,
            patch.object(self.node, "_auto_continue_translate") as continuation,
        ):
            self.assertEqual(
                self.translate(image=PIXEL, image_resize_mode="processor", external_text="ignored",
                               long_text_strategy="auto-continue",
                               max_input_tokens=0, max_new_tokens=768, quantization="bnb-8bit"),
                ["translated"],
            )
        first, retry = image_stage.call_args_list
        self.assertEqual(first.args[0], retry.args[0])
        self.assertEqual(retry.kwargs, {"eot_relaxed_retry": True})
        public, pass_two = [call.args[0] for call in text_stage.call_args_list]
        self.assertEqual(public.long_text_strategy, "auto-continue")
        self.assertEqual((pass_two.text, pass_two.image, pass_two.external_text), ("long" * 150, None, None))
        self.assertEqual((pass_two.prompt_mode, pass_two.long_text_strategy, pass_two.image_two_pass),
                         ("auto", "disable", False))
        self.assertEqual((pass_two.max_input_tokens, pass_two.max_new_tokens, pass_two.quantization),
                         (0, 768, "bnb-8bit"))
        continuation.assert_not_called()


class PipelineStructureTests(unittest.TestCase):
    NODE = REPOSITORY_ROOT / "nodes" / "translate_node.py"
    MODULES = ("node_inputs", "generation", "text_inputs", "image_inputs", "long_text")
    TRANSITIONS = {
        "_translate_one": ["self._translate_image(request)"],
        "_text_result": [
            "self._translate_one(replace(request, prompt_mode=PromptMode.AUTO.value), eot_relaxed_retry=True)",
            "self._translate_one(replace(request, prompt_mode=PromptMode.PLAIN.value), retry_plain_on_empty=False)",
        ],
        "_translate_image": [
            "self._translate_image(replace(request), eot_relaxed_retry=True)",
            'self._translate_one(derived_text_request(request, image_result, prompt_mode="auto", image_two_pass=False))',
        ],
        "_auto_continue_translate": [
            'self._translate_one(derived_text_request(request, instruction, prompt_mode="plain"), retry_plain_on_empty=False)',
        ],
        "_segmented_translate": [
            "self._translate_one(derived_text_request(request, part, prompt_mode=request.prompt_mode))",
        ],
    }

    def assert_request_transitions(self, node_source):
        tree = ast.parse(node_source)
        methods = {method.name: method for method in ast.walk(tree) if isinstance(method, ast.FunctionDef)}
        for name, expected in self.TRANSITIONS.items():
            calls = [
                node for node in ast.walk(methods[name])
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and ast.unparse(node.func) in ("self._translate_one", "self._translate_image")
            ]
            actual = [ast.dump(node) for node in sorted(calls, key=lambda call: call.lineno)]
            self.assertEqual(actual, [ast.dump(ast.parse(call, mode="eval").body) for call in expected], name)
        auto_budget = [node for node in ast.walk(methods["_translate_one"])
                       if isinstance(node, ast.Call) and ast.unparse(node.func) == "replace"]
        self.assertEqual([ast.unparse(node) for node in auto_budget],
                         ["replace(request, max_input_tokens=resolve_input_budget(tokenizer, request))"])
        inputs_path = REPOSITORY_ROOT / "utils" / "node_inputs.py"
        inputs = ast.parse(inputs_path.read_text(encoding="utf-8"))
        derived = next(node for node in inputs.body
                       if isinstance(node, ast.FunctionDef) and node.name == "derived_text_request")
        replacement, = [node for node in ast.walk(derived)
                        if isinstance(node, ast.Call) and ast.unparse(node.func) == "replace"]
        self.assertEqual([ast.unparse(arg) for arg in replacement.args], ["request"])
        self.assertEqual({kw.arg: ast.unparse(kw.value) for kw in replacement.keywords}, {
            "text": "text", "external_text": "None", "image": "None", "image_enhance": "False",
            "image_resize_mode": "'letterbox'", "image_two_pass": "image_two_pass",
            "chinese_conversion_only": "False", "chinese_conversion_direction": "'auto_flip'",
            "prompt_mode": "prompt_mode", "long_text_strategy": "'disable'",
        })

    def test_recursive_retries_keep_the_request_and_change_only_documented_fields(self):
        self.assert_request_transitions(self.NODE.read_text(encoding="utf-8"))

    def test_transition_guard_rejects_dropped_non_strategy_input(self):
        source = self.NODE.read_text(encoding="utf-8")
        original = "replace(request, prompt_mode=PromptMode.AUTO.value)"
        self.assertEqual(source.count(original), 1)
        mutated = source.replace(original, "replace(request, prompt_mode=PromptMode.AUTO.value, quantization='none')")
        with self.assertRaisesRegex(AssertionError, "_text_result"):
            self.assert_request_transitions(mutated)

    def test_file_and_function_limits_and_single_generation_call(self):
        calls = []
        for file in (self.NODE, *(REPOSITORY_ROOT / "utils" / f"{n}.py" for n in self.MODULES)):
            with self.subTest(file=file.name):
                source = file.read_text(encoding="utf-8")
                self.assertLessEqual(len(source.splitlines()), 700 if file == self.NODE else 500)
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, ast.FunctionDef):
                        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                        self.assertLessEqual(node.end_lineno - start + 1, 120, node.name)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "generate":
                        calls.append(file.name)
        self.assertEqual(calls, ["generation.py"])
