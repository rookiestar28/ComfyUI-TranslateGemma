import re

from .runtime_constants import (
    AUTO_CONTINUE_OVERLAP_MIN_LENGTH, AUTO_CONTINUE_OVERLAP_WINDOW,
    AUTO_CONTINUE_TRANSLATION_TAIL_CHARS,
)


def find_overlap_length(tail: str, head: str, min_length: int = 40) -> int:
    """
    Find the longest suffix of `tail` that matches a prefix of `head`.

    Returns the length of the overlap, or 0 if no significant overlap found.
    Used for overlap trimming in auto-continue mode.
    """
    if not tail or not head:
        return 0

    # Normalize whitespace for comparison
    tail_norm = " ".join(tail.split())
    head_norm = " ".join(head.split())

    max_check = min(len(tail_norm), len(head_norm), AUTO_CONTINUE_OVERLAP_WINDOW)
    best_overlap = 0

    for length in range(min_length, max_check + 1):
        suffix = tail_norm[-length:]
        prefix = head_norm[:length]
        if suffix.lower() == prefix.lower():
            best_overlap = length

    return best_overlap


def trim_overlap(accumulated: str, continuation: str, debug: bool = False) -> str:
    """
    Trim overlapping prefix from continuation based on accumulated output.

    If the tail of `accumulated` overlaps with the prefix of `continuation`,
    remove that prefix from `continuation` to avoid duplicated text.
    """
    if not accumulated or not continuation:
        return continuation

    # Use the tail of accumulated for overlap detection
    tail_window = accumulated[-AUTO_CONTINUE_OVERLAP_WINDOW:] if len(accumulated) > AUTO_CONTINUE_OVERLAP_WINDOW else accumulated

    overlap_len = find_overlap_length(
        tail_window, continuation, min_length=AUTO_CONTINUE_OVERLAP_MIN_LENGTH
    )

    if overlap_len > 0:
        # Find the actual position in unnormalized continuation to trim
        # Since we normalized whitespace, we need to find approximately where to cut
        head_norm = " ".join(continuation.split())
        if len(head_norm) >= overlap_len:
            # Count characters in original string until we've passed overlap_len normalized chars
            char_count = 0
            orig_pos = 0
            for i, ch in enumerate(continuation):
                if not ch.isspace() or (i > 0 and not continuation[i-1].isspace()):
                    char_count += 1
                if char_count >= overlap_len:
                    orig_pos = i + 1
                    break
            trimmed = continuation[orig_pos:].lstrip()
            if debug:
                print(f"[TranslateGemma] Auto-continue overlap trimmed: {overlap_len} chars")
            return trimmed

    return continuation


def continuation_prompt(input_text: str, accumulated: str, target_language: str) -> str:
    # Build continuation prompt
    # Use only tail of source and accumulated to prevent context explosion
    source_tail = input_text
    if len(input_text) > 2000:
        source_tail = "..." + input_text[-1500:]

    # Use only the tail of accumulated translation to avoid context overflow
    translation_tail = accumulated
    if len(accumulated) > AUTO_CONTINUE_TRANSLATION_TAIL_CHARS:
        translation_tail = "..." + accumulated[-AUTO_CONTINUE_TRANSLATION_TAIL_CHARS:]

    return (
        f"Your previous translation was incomplete. Continue translating the remaining part. "
        f"Do NOT repeat already translated text. Output only the continuation in {target_language}. "
        f"No explanations.\n\n"
        f"Source text:\n{source_tail}\n\n"
        f"Translation so far:\n{translation_tail}\n\n"
        f"Continue translation:"
    )


def split_paragraphs(input_text: str) -> list[str]:
    """Keep the original blank-line separators, including their line endings."""
    return re.split(r"(\r?\n\s*\n)", input_text)
