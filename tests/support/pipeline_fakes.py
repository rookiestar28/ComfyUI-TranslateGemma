"""Scripted model and tokenizer doubles for the offline node tests."""

from collections import deque
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace


END_OF_TURN = 2
EOS = 1
WRAPPER = 3
TEXT_OFFSET = 100


def pipeline_dependencies(model_root, unexpected_download):
    torch = ModuleType("torch")
    torch.dtype = object
    torch.float32 = "float32"
    torch.Tensor = TokenBatch
    torch.inference_mode = nullcontext
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = unexpected_download
    transformers.AutoProcessor = unexpected_download
    transformers.AutoModelForImageTextToText = unexpected_download
    transformers.StoppingCriteria = object
    transformers.StoppingCriteriaList = list
    transformers.__version__ = "offline-test"

    folders = ModuleType("folder_paths")
    folders.models_dir = str(model_root)
    folders.get_folder_paths = lambda _name: [str(model_root)]
    folders.add_model_folder_path = lambda *_args: None
    comfy = ModuleType("comfy")
    comfy.__path__ = []
    management = ModuleType("comfy.model_management")
    comfy.model_management = management
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = unexpected_download
    pillow = ModuleType("PIL")
    pillow.Image = SimpleNamespace(Image=ImageStub)
    pillow.ImageOps = pillow.ImageFilter = pillow.ImageEnhance = None
    return {
        "torch": torch,
        "transformers": transformers,
        "folder_paths": folders,
        "comfy": comfy,
        "comfy.model_management": management,
        "huggingface_hub": hub,
        "PIL": pillow,
    }


class ImageStub:
    size = (1, 1)
    mode = "RGB"

    def save(self, path, *, format):
        if format != "PNG":
            raise AssertionError("expected temporary PNG output")
        Path(path).write_bytes(b"synthetic image")


def encode(text):
    return [ord(character) + TEXT_OFFSET for character in text]


def decode(ids, skip_special_tokens):
    special = {END_OF_TURN: "<end_of_turn>", EOS: "<eos>", WRAPPER: "<start_of_turn>model\n"}
    return "".join(
        ("" if skip_special_tokens else special.get(token, ""))
        if token < TEXT_OFFSET else chr(token - TEXT_OFFSET)
        for token in ids
    )


class TokenRow(list):
    def __getitem__(self, index):
        selected = super().__getitem__(index)
        return TokenRow(selected) if isinstance(index, slice) else selected

    def tolist(self):
        return list(self)


class TokenBatch:
    def __init__(self, ids):
        self.row = TokenRow(ids)
        self.shape = (1, len(self.row))

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self.row

    def dim(self):
        return 2

    def to(self, device):
        if device != "cpu":
            raise AssertionError(f"unexpected input device {device!r}")
        return self

    def is_floating_point(self):
        return False


class Tokenizer:
    eos_token_id = EOS
    unk_token_id = 0
    model_max_length = 4096
    truncation_side = "left"

    def __init__(self):
        self.plain_calls = []

    def __call__(
        self, text, *, return_tensors=None, add_special_tokens=True, truncation=False, max_length=None
    ):
        ids = encode(text)
        if not add_special_tokens:
            return {"input_ids": ids}
        if return_tensors != "pt":
            raise AssertionError("expected tensor tokenization for a plain prompt")
        self.plain_calls.append((text, truncation, max_length, self.truncation_side))
        if truncation:
            ids = ids[:max_length] if self.truncation_side == "right" else ids[-max_length:]
        return {"input_ids": TokenBatch(ids)}

    @staticmethod
    def decode(ids, *, skip_special_tokens):
        return decode(ids, skip_special_tokens)

    @staticmethod
    def convert_tokens_to_ids(token):
        return END_OF_TURN if token == "<end_of_turn>" else 0


class Processor:
    def __init__(self):
        self.tokenizer = Tokenizer()
        self.calls = []
        self.has_wrapper = True
        self.image_modes = {"memory", "inline", "url"}
        self.template_failure = None

    def apply_chat_template(
        self, messages, *, images=None, tokenize, add_generation_prompt,
        return_dict, return_tensors, truncation=False, max_length=None
    ):
        if (tokenize, add_generation_prompt, return_dict, return_tensors) != (True, True, True, "pt"):
            raise AssertionError("unexpected chat template options")
        content = messages[0]["content"][0]
        if content["type"] == "text":
            self.calls.append(("text", content, max_length))
            if self.template_failure:
                raise self.template_failure
            wrapper = WRAPPER if self.has_wrapper else EOS
            ids = [EOS, *encode(content["text"]), END_OF_TURN, wrapper]
        else:
            mode = "memory" if images is not None else "inline" if "image" in content else "url"
            self.calls.append((mode, content, max_length))
            if mode not in self.image_modes:
                raise ValueError(f"unsupported image representation {mode}")
            ids = [EOS] * 32
        return {"input_ids": TokenBatch(ids[:max_length] if truncation else ids)}

    @staticmethod
    def decode(ids, *, skip_special_tokens):
        return decode(ids, skip_special_tokens)


class ScriptedModel:
    def __init__(self, on_generate):
        self.responses = deque()
        self.calls = []
        self.on_generate = on_generate

    def script(self, *responses):
        self.responses.extend(responses)

    @staticmethod
    def parameters():
        return iter([SimpleNamespace(device="cpu")])

    def eval(self):
        return self

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        self.on_generate()
        if not self.responses:
            raise AssertionError("generation ran beyond the scripted responses")
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        suffix, terminator = response
        return [TokenRow([*kwargs["input_ids"][0], *encode(suffix), terminator])]
