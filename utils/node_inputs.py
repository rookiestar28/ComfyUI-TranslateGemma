from dataclasses import dataclass, fields, replace
from typing import Any, Iterator, Mapping


@dataclass(frozen=True, slots=True)
class TranslationRequest:
    text: str = ""
    target_language: str = "English"
    model_size: str = "4B"
    device: str = "default"
    image: Any = None
    image_enhance: bool = False
    image_resize_mode: str = "letterbox"
    image_two_pass: bool = True
    source_language: str = "Auto Detect"
    external_text: str | None = None
    prompt_mode: str = "auto"
    max_new_tokens: int = 512
    max_input_tokens: int = 2048
    truncate_input: bool = True
    strict_context_limit: bool = True
    keep_model_loaded: bool = True
    debug: bool = False
    chinese_conversion_only: bool = False
    chinese_conversion_direction: str = "auto_flip"
    long_text_strategy: str = "disable"
    quantization: str = "none"


_FIELD_RULES = tuple(
    (field.name, field.default, type(field.default))
    for field in fields(TranslationRequest)
)


def normalize_requests(values: Mapping[str, Any]) -> Iterator[TranslationRequest]:
    raw_values = {name: values[name] for name, _, _ in _FIELD_RULES}
    batch_size = max(
        [1, *(len(value) for value in raw_values.values() if isinstance(value, (list, tuple)))]
    )
    for index in range(batch_size):
        normalized: dict[str, Any] = {}
        for name, default, convert in _FIELD_RULES:
            value = raw_values[name]
            if isinstance(value, (list, tuple)):
                # An empty connected text socket overrides the widget; None falls back to it.
                value = value[min(index, len(value) - 1)] if value else (
                    "" if name == "external_text" else default
                )
            if name == "image":
                normalized[name] = value
            elif value is None:
                normalized[name] = default
            elif name == "external_text":
                normalized[name] = str(value)
            else:
                normalized[name] = convert(value)
        # Older workflows may use the underscore spelling.
        if normalized["long_text_strategy"] == "auto_continue":
            normalized["long_text_strategy"] = "auto-continue"
        yield from _expand_image_frames(TranslationRequest(**normalized))


def _expand_image_frames(request: TranslationRequest) -> Iterator[TranslationRequest]:
    """Give every frame of an IMAGE batch its own request, so each one is translated."""
    # Only `shape` and slicing are used: this module must not import torch.
    shape = getattr(request.image, "shape", None)
    # Conversion-only mode never reads the image.
    if request.chinese_conversion_only or shape is None or len(shape) != 4 or shape[0] == 1:
        yield request
        return
    frames = int(shape[0])
    if frames == 0:
        raise ValueError("The image batch has no frames. Connect at least one image.")
    print(f"[TranslateGemma] Image batch: {frames} frames, translating each in order.")
    for index in range(frames):
        # A slice is a view, so memory use does not grow with the batch.
        yield replace(request, image=request.image[index:index + 1])


def derived_text_request(
    request: TranslationRequest, text: str, *, prompt_mode: str, image_two_pass: bool = True
) -> TranslationRequest:
    """Start a text stage with its own input and disable recursive long-text handling."""
    return replace(
        request,
        text=text,
        external_text=None,
        image=None,
        image_enhance=False,
        image_resize_mode="letterbox",
        image_two_pass=image_two_pass,
        chinese_conversion_only=False,
        chinese_conversion_direction="auto_flip",
        prompt_mode=prompt_mode,
        long_text_strategy="disable",
    )
