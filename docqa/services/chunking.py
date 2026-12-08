import re
from bisect import bisect_right

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_long(piece: str, size: int) -> list[str]:
    """Break a piece longer than `size` (e.g. a code block) at spaces."""
    parts = []
    while len(piece) > size:
        cut = piece.rfind(" ", 1, size + 1)  # the last space that fits, so a word that fits is never split
        cut = cut if cut != -1 else size  # a word longer than the window has to be cut
        parts.append(piece[:cut].strip())
        piece = piece[cut:].strip()
    if piece:
        parts.append(piece)
    return parts


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """The text of each chunk; see `chunk_spans`."""
    return [chunk for chunk, _, _ in chunk_spans(text, size, overlap)]


def chunk_pages(text: str, size: int, overlap: int) -> list[tuple[str, int | None, int | None]]:
    """Chunks with the first and last page each one comes from.

    Text from a paged file ends every page with a form feed. Text without one has no pages: (chunk, None, None).
    The chunks themselves are the same either way, because a form feed is ordinary white space to the chunker.
    """
    spans = chunk_spans(text, size, overlap)
    if "\f" not in text:
        return [(chunk, None, None) for chunk, _, _ in spans]
    starts: list[int] = []  # where each page that has text begins in the white-space-normalised text
    numbers: list[int] = []
    offset = 0
    for number, page in enumerate(text.split("\f"), start=1):
        length = len(" ".join(page.split()))
        if length:
            starts.append(offset)
            numbers.append(number)
            offset += length + 1  # the space that joins it to the next page

    def page_at(position: int) -> int:
        return numbers[bisect_right(starts, position) - 1]

    return [(chunk, page_at(start), page_at(end - 1)) for chunk, start, end in spans]


def chunk_spans(text: str, size: int, overlap: int) -> list[tuple[str, int, int]]:
    """Pack whole sentences into chunks of at most `size` characters.

    Consecutive chunks share trailing sentences totalling at most `overlap` characters, so a
    definition is not split from its lead-in. Sentences longer than `size` are split at spaces.
    Each chunk comes with where it starts and ends in the white-space-normalised text.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")

    text = " ".join(text.split())
    if not text:
        return []

    units = []
    for sentence in _SENTENCE_END.split(text):
        units.extend(_split_long(sentence, size) if len(sentence) > size else [sentence])

    chunks: list[tuple[str, int, int]] = []
    current: list[str] = []
    starts: list[int] = []  # where each unit of `current` begins in `text`
    cursor = 0  # end of the last unit placed; units are consecutive, so each is found right after it

    def emit() -> None:
        chunks.append((" ".join(current), starts[0], starts[-1] + len(current[-1])))

    length = 0  # characters in `current`, joined by single spaces
    for unit in units:
        position = text.find(unit, cursor)
        cursor = position + len(unit)
        added = len(unit) + (1 if current else 0)
        if current and length + added > size:
            emit()
            tail, tail_len = [], 0
            for prev in reversed(current):
                if tail_len + len(prev) + (1 if tail else 0) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + (1 if len(tail) > 1 else 0)
            while tail and tail_len + 1 + len(unit) > size:  # the overlap must leave room for the new sentence
                tail.pop(0)
                tail_len = len(" ".join(tail))
            starts = starts[len(starts) - len(tail):]
            current, length = tail, tail_len
            added = len(unit) + (1 if current else 0)
        current.append(unit)
        starts.append(position)
        length += added
    if current:
        emit()

    # drop a trailing chunk that only repeats the previous chunk's overlap
    if len(chunks) > 1 and chunks[-1][0] in chunks[-2][0]:
        chunks.pop()
    return chunks
