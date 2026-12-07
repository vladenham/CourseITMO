import re
from collections.abc import Iterator

from .chunking import (PARAGRAPH_BREAK, WORD_BREAK, Span, fixed_windows, natural_units,
                       pack_units, partition, sentence_spans, token_count)

LINE_SEPARATORS = (re.compile(r"\n\n"), re.compile(r"\n"), re.compile(r" "))


def line_spans(text: str, start: int, end: int, size: int, overlap: int,
               depth: int = 0) -> Iterator[Span]:
    for level in range(depth, len(LINE_SEPARATORS)):
        cuts = [m.start() for m in LINE_SEPARATORS[level].finditer(text, start, end) if m.start() > start]
        if not cuts:
            continue
        small = []
        for left, right in partition(start, end, iter(cuts)):
            if token_count(text[left:right]) <= size:
                small.append((left, right))
                continue
            yield from pack_units(text, iter(small), size, overlap)
            small = []
            yield from line_spans(text, left, right, size, overlap, level + 1)
        yield from pack_units(text, iter(small), size, overlap)
        return
    yield from fixed_windows(text, start, end, size, overlap)


def word_suffix(text: str, start: int, end: int, overlap: int) -> int:
    kept = end
    for match in reversed(list(WORD_BREAK.finditer(text, start, end))):
        if token_count(text[match.end():end]) > overlap:
            break
        kept = match.end()
    return kept


def balanced_spans(text: str, start: int, end: int, size: int, overlap: int) -> Iterator[Span]:
    ends = [right for a, b in sentence_spans(text, start, end)
            for _, right in natural_units(text, a, b, size)]
    paragraph_ends = {m.end() for m in PARAGRAPH_BREAK.finditer(text, start, end)}
    left = start
    uncovered = start
    i = 0
    while i < len(ends):
        if token_count(text[left:ends[i]]) > size:
            left = uncovered
        j = i
        preferred = None
        while j < len(ends):
            length = token_count(text[left:ends[j]])
            if length > size:
                break
            if ends[j] in paragraph_ends and length * 5 >= size * 4:
                preferred = j
            j += 1
        if j == i:
            raise ValueError("A recursive sentence unit exceeded the token limit")
        stop = j - 1 if preferred is None or j == len(ends) else preferred
        uncovered = ends[stop]
        yield left, uncovered
        i = stop + 1
        left = word_suffix(text, left, uncovered, overlap) if overlap else uncovered
