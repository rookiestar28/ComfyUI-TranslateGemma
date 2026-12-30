"""An IMAGE batch must translate every frame, one string per frame."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from support.pipeline_fakes import pipeline_dependencies
from support.repository_modules import REPOSITORY_ROOT, repository_importer


class Frames:
    """The part of a tensor the normalizer may use: a shape and first-axis slices."""

    def __init__(self, ids, frame_shape=(4, 4, 3)):
        self.ids = list(ids)
        self.shape = (len(self.ids), *frame_shape)

    def __getitem__(self, index):
        assert isinstance(index, slice), "a slice keeps the four dimensions"
        return Frames(self.ids[index], self.shape[1:])


class Plane:
    shape = (4, 4, 3)

    def __getitem__(self, index):
        raise AssertionError("a single image must not be sliced")


class ImageBatchTests(unittest.TestCase):
    def setUp(self):
        load = repository_importer(self)
        self.inputs = load("utils.node_inputs")
        self.output = io.StringIO()

    def normalize(self, **values):
        defaults = {name: default for name, default, _ in self.inputs._FIELD_RULES}
        with redirect_stdout(self.output):
            return list(self.inputs.normalize_requests({**defaults, **values}))

    def test_three_frames_give_three_requests_in_order(self):
        requests = self.normalize(image=[Frames("abc")], target_language=["French"])
        self.assertEqual([request.image.ids for request in requests], [["a"], ["b"], ["c"]])
        self.assertEqual({len(request.image.shape) for request in requests}, {4})
        self.assertEqual({request.target_language for request in requests}, {"French"})
        self.assertEqual(self.output.getvalue().count("3 frames"), 1)

    def test_a_bare_batch_outside_a_list_is_expanded_too(self):
        requests = self.normalize(image=Frames("ab"))
        self.assertEqual([request.image.ids for request in requests], [["a"], ["b"]])

    def test_list_inputs_stay_aligned_with_their_batch(self):
        requests = self.normalize(image=[Frames("ab"), Frames("cde")], target_language=["French", "German"])
        self.assertEqual(
            [(request.image.ids, request.target_language) for request in requests],
            [(["a"], "French"), (["b"], "French"),
             (["c"], "German"), (["d"], "German"), (["e"], "German")],
        )

    def test_other_inputs_are_passed_through_unchanged(self):
        single, plane = Frames("a"), Plane()
        for image in (single, plane, None):
            with self.subTest(image=image):
                request, = self.normalize(image=[image], text=["source"])
                self.assertIs(request.image, image)
        first, second = self.normalize(image=[single, plane])
        self.assertIs(first.image, single)
        self.assertIs(second.image, plane)
        self.assertEqual(self.output.getvalue(), "")

    def test_chinese_conversion_only_does_not_expand_or_reject(self):
        for batch in (Frames("abc"), Frames("")):
            with self.subTest(frames=len(batch.ids)):
                request, = self.normalize(image=[batch], chinese_conversion_only=[True])
                self.assertIs(request.image, batch)

    def test_an_empty_batch_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "no frames"):
            self.normalize(image=[Frames("")])

    def test_the_node_returns_one_result_per_frame(self):
        scratch = REPOSITORY_ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        dependencies = pipeline_dependencies(root, Mock(side_effect=AssertionError("unexpected model load")))
        self.enterContext(patch.dict(sys.modules, dependencies))
        module = repository_importer(self)("nodes.translate_node")
        node = module.TranslateGemmaNode()
        seen = []

        def translate_image(request, **_kwargs):
            seen.append(replace(request))
            return (f"{request.target_language}:{''.join(request.image.ids)}",)

        with patch.object(node, "_translate_image", side_effect=translate_image), redirect_stdout(self.output):
            result = node.translate(
                text=[""], target_language=["French", "German"], model_size=["4B"],
                image=[Frames("ab"), Frames("c")], source_language=["English"],
            )
        self.assertEqual(result, (["French:a", "French:b", "German:c"],))
        self.assertEqual(len(seen), 3)


if __name__ == "__main__":
    unittest.main()
