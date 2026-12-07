import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pysbd
import tiktoken

TOKENIZER = tiktoken.get_encoding("cl100k_base")
STRATEGIES = ("fixed_512", "fixed_1024", "recursive_512", "semantic", "structure", "page", "proposition",
              "topic_based")
HEADING = re.compile(r"(?m)^#{1,6}[ \t]+(.+)$")
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n+")
WORD_BREAK = re.compile(r"\s+")
SENTENCES = pysbd.Segmenter(language="en", clean=False, char_span=True)
Span = tuple[int, int]
PagePart = tuple[int, int, int]


def token_count(text: str) -> int:
    return len(TOKENIZER.encode_ordinary(text))


def token_prefix(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    ids = TOKENIZER.encode_ordinary(text)
    if len(ids) <= limit:
        return text
    while limit > 0:
        prefix = TOKENIZER.decode(ids[:limit], errors="ignore")
        if token_count(prefix) <= limit:
            return prefix
        limit -= 1
    return ""


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    text: str
    parts: tuple[PagePart, ...]

    def pages_in_prefix(self, length: int) -> list[int]:
        return [page for page, start, end in self.parts if self.text[start:min(end, length)].strip()]


@dataclass(frozen=True)
class SourceDocument:
    id: str
    title: str
    text: str
    pages: tuple[PagePart, ...]

    @classmethod
    def from_record(cls, doc: dict):
        pieces = []
        pages = []
        offset = 0
        for page, text in enumerate(doc["pages"], 1):
            if not re.search(r"\w", text):
                continue
            pieces.append(text)
            pages.append((page, offset, offset + len(text)))
            offset += len(text) + 2
        return cls(doc["id"], doc["title"], "\n\n".join(pieces), tuple(pages))

    def chunk(self, start: int, end: int) -> Chunk:
        text = self.text[start:end]
        adjusted_start = start + len(text) - len(text.lstrip())
        adjusted_end = start + len(text.rstrip())
        parts = tuple(
            (page, max(left, adjusted_start) - adjusted_start, min(right, adjusted_end) - adjusted_start)
            for page, left, right in self.pages if left < adjusted_end and right > adjusted_start
        )
        return Chunk(self.id, text.strip(), parts)


def fixed_windows(text: str, start: int, end: int, size: int, overlap: int) -> Iterator[Span]:
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than the window")
    while start < end:
        remaining = text[start:end]
        piece = token_prefix(remaining, size)
        if not piece:
            raise ValueError("Token window is too small to hold the next character")
        stop = start + len(piece)
        yield start, stop
        if stop == end:
            return
        step = token_count(piece) - overlap
        start += max(1, len(token_prefix(piece, step)))


def partition(start: int, end: int, cuts: Iterator[int]) -> list[Span]:
    boundaries = [start, *sorted({cut for cut in cuts if start < cut < end}), end]
    return list(zip(boundaries, boundaries[1:]))


def sentence_spans(text: str, start: int, end: int) -> list[Span]:
    bounds = partition(start, end, (match.end() for match in PARAGRAPH_BREAK.finditer(text, start, end)))
    sentences = []
    for left, right in bounds:
        subsections = partition(left, right, (m.end() for m in HEADING.finditer(text, left, right)))
        for begin, stop in subsections:
            spans = SENTENCES.segment(text[begin:stop])
            cuts = (begin + span.start for span in spans[1:])
            sentences.extend(partition(begin, stop, cuts))
    return sentences


def natural_units(text: str, start: int, end: int, size: int, depth: int = 0) -> Iterator[Span]:
    if token_count(text[start:end]) <= size:
        yield start, end
        return
    if depth == 0:
        units = partition(start, end, (m.end() for m in PARAGRAPH_BREAK.finditer(text, start, end)))
    elif depth == 1:
        units = sentence_spans(text, start, end)
    elif depth == 2:
        units = partition(start, end, (m.end() for m in WORD_BREAK.finditer(text, start, end)))
    else:
        yield from fixed_windows(text, start, end, size, 0)
        return
    for left, right in units:
        yield from natural_units(text, left, right, size, depth + 1)


def pack_units(text: str, units: Iterator[Span], size: int, overlap: int = 0) -> Iterator[Span]:
    buffer: list[Span] = []
    for left, right in units:
        if buffer and token_count(text[buffer[0][0]:right]) > size:
            yield buffer[0][0], buffer[-1][1]
            while buffer:
                start = buffer[0][0]
                if token_count(text[start:left]) <= overlap and token_count(text[start:right]) <= size:
                    break
                buffer.pop(0)
        buffer.append((left, right))
    if buffer:
        yield buffer[0][0], buffer[-1][1]


def section_spans(text: str) -> list[Span]:
    return partition(0, len(text), (match.start() for match in HEADING.finditer(text)))


def semantic_chunks(documents: list[SourceDocument], embed: Callable[[list[str]], np.ndarray]) -> list[Chunk]:
    units = [
        (doc, span) for doc in documents for span in sentence_spans(doc.text, 0, len(doc.text))
        if doc.text[slice(*span)].strip()
    ]
    vectors = embed([doc.text[slice(*span)].strip() for doc, span in units])
    chunks = []
    previous_doc = units[0][0]
    start, end = units[0][1]
    for index, (doc, (left, right)) in enumerate(units[1:], 1):
        same_document = doc.id == previous_doc.id
        score = float(vectors[index - 1] @ vectors[index]) if same_document else -1.0
        if score < 0.7 or token_count(doc.text[start:right]) > 1024:
            chunks.append(previous_doc.chunk(start, end))
            start = left
        end = right
        previous_doc = doc
    chunks.append(previous_doc.chunk(start, end))
    return [
        chunk for group in chunks for chunk in split_long_semantic(group)
        if chunk.text
    ]


def split_long_semantic(chunk: Chunk) -> Iterator[Chunk]:
    if token_count(chunk.text) <= 1024:
        yield chunk
        return
    for left, right in fixed_windows(chunk.text, 0, len(chunk.text), 1024, 0):
        parts = tuple(
            (page, max(start, left) - left, min(end, right) - left)
            for page, start, end in chunk.parts if start < right and end > left
        )
        yield Chunk(chunk.doc_id, chunk.text[left:right], parts)


@dataclass(frozen=True)
class PropositionInput:
    doc_id: str
    page: int
    content: str
    prompt: str


def proposition_inputs(documents: list[SourceDocument]) -> list[PropositionInput]:
    inputs = []
    for doc in documents:
        headings = [(match.start(), match.group(1).strip()) for match in HEADING.finditer(doc.text)]
        for page, left, right in doc.pages:
            spans = partition(left, right, (position for position, _ in headings))
            for start, end in spans:
                section = next((name for position, name in reversed(headings) if position <= start), "")
                units = natural_units(doc.text, start, end, 128)
                for begin, stop in pack_units(doc.text, units, 128):
                    content = doc.text[begin:stop].strip()
                    if content:
                        prompt = f"Title: {doc.title}. Section: {section}. Content: {content}"
                        inputs.append(PropositionInput(doc.id, page, content, prompt))
    return inputs


def verbatim_chunks(strategy: str, documents: list[SourceDocument]) -> list[Chunk]:
    result = []
    for doc in documents:
        if strategy == "fixed_512":
            spans = fixed_windows(doc.text, 0, len(doc.text), 512, 50)
        elif strategy == "fixed_1024":
            spans = fixed_windows(doc.text, 0, len(doc.text), 1024, 100)
        elif strategy == "recursive_512":
            units = natural_units(doc.text, 0, len(doc.text), 512)
            spans = pack_units(doc.text, units, 512, 50)
        elif strategy == "structure":
            spans = (
                span for start, end in section_spans(doc.text)
                for span in pack_units(doc.text, natural_units(doc.text, start, end, 1024), 1024)
            )
        elif strategy == "page":
            spans = ((start, end) for _, start, end in doc.pages)
        else:
            raise ValueError(f"Unknown verbatim strategy: {strategy}")
        result.extend(doc.chunk(start, end) for start, end in spans if doc.text[start:end].strip())
    return result


def adaptive_k(lengths: list[int], budget: int) -> int:
    return min(len(lengths), max(1, math.floor(budget / (sum(lengths) / len(lengths)) + 0.5)))
