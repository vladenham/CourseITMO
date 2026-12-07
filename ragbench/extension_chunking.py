import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from statistics import median

import numpy as np

from .chunking import (fixed_windows, natural_units, pack_units, partition, sentence_spans,
                       token_count, token_prefix)
from .topic_chunking import SEPARATOR, TOPIC_BASED, TOPIC_MAX_TOKENS, topic_spans
from .recursive_variants import balanced_spans, line_spans


@dataclass(frozen=True)
class Piece:
    doc: str
    left: int
    right: int
    generated: str | None = None
    source_spans: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Method:
    name: str
    kind: str
    maximum: int = 1024
    overlap: int = 0
    threshold: float = 0.7
    buffer: int = 1
    minimum: int = 0
    window: int = 0
    protected: bool = False


BASE = Method("fixed_512", "fixed", 512, 50)
RECURSIVE = Method("recursive_512", "recursive", 512, 50)
ORIGINAL = Method("semantic_070", "semantic")
TOPIC = Method(TOPIC_BASED, "topic", TOPIC_MAX_TOKENS)
STANDARD = (BASE, Method("fixed_1024", "fixed", 1024, 100), RECURSIVE,
            Method("structure", "structure"), ORIGINAL)


def blocks(doc):
    return partition(0, len(doc["text"]), iter(doc["boundaries"]))


def sentences(doc):
    text = doc["text"]
    fences = [(m.start(), m.end()) for m in re.finditer(
        r"(?ms)^ *```[^\n]*\n.*?^ *```[^\n]*(?:\n|$)", text)]
    for left, right in partition(0, len(text), (x for fence in fences for x in fence)):
        if (left, right) in fences:
            yield left, right
        else:
            yield from sentence_spans(text, left, right)


def safe_units(text, spans, maximum):
    for left, right in spans:
        if token_count(text[left:right]) <= maximum:
            yield left, right
        else:
            yield from natural_units(text, left, right, maximum)


def semantic_scores(documents, units, embed, width):
    left_right = {}
    texts = set()
    for doc in documents:
        key, text = doc["id"], doc["text"]
        spans = units[key]
        pairs = [(text[spans[max(0, i - width)][0]:spans[i - 1][1]].strip(),
                  text[spans[i][0]:spans[min(i + width, len(spans)) - 1][1]].strip())
                 for i in range(1, len(spans))]
        texts.update(value for pair in pairs for value in pair)
        left_right[key] = pairs
    ordered = sorted(texts)
    vectors = embed(ordered)
    reverse = {value: i for i, value in enumerate(ordered)}
    return {key: np.array([float(vectors[reverse[a]] @ vectors[reverse[b]]) for a, b in pairs])
            for key, pairs in left_right.items()}


def semantic_segments(text, units, scores, method, hard_cuts):
    if not units:
        return []
    output = []
    start, current_end = units[0]
    for score, (left, right) in zip(scores, units[1:], strict=True):
        structural = any(current_end <= cut <= left for cut in hard_cuts)
        if structural or score < method.threshold or token_count(text[start:right]) > method.maximum:
            output.append((start, current_end))
            start = left
        current_end = right
    output.append((start, current_end))
    return list(safe_units(text, output, method.maximum))


def merge_small(text, regions, units, scores, method, hard_cuts):
    if not method.minimum:
        return regions
    boundaries = {left: score for score, (left, _) in zip(scores, units[1:], strict=True)}
    i = 0
    while i < len(regions):
        left, right = regions[i]
        if token_count(text[left:right]) >= method.minimum:
            i += 1
            continue
        candidates = []
        for j in (i - 1, i + 1):
            if not 0 <= j < len(regions):
                continue
            a, b = sorted((i, j))
            start, end = regions[a][0], regions[b][1]
            boundary = regions[b][0]
            if (not any(regions[a][1] <= cut <= boundary for cut in hard_cuts)
                    and token_count(text[start:end]) <= method.maximum):
                candidates.append((boundaries.get(boundary, -1.0), -a, a, b))
        if not candidates:
            i += 1
            continue
        _, _, a, b = max(candidates)
        regions[a:b + 1] = [(regions[a][0], regions[b][1])]
        i = a
    return regions


def add_overlap(text, regions, units, method, hard_cuts):
    starts = [left for left, _ in units]
    for i, (left, right) in enumerate(regions):
        if i and method.overlap:
            previous_left, previous_right = regions[i - 1]
            lower = max([previous_left, *(cut for cut in hard_cuts if cut <= left)])
            for start in reversed(starts[bisect_left(starts, lower):bisect_left(starts, left)]):
                if start >= previous_right:
                    continue
                if (token_count(text[start:left]) > method.overlap
                        or token_count(text[start:right]) > method.maximum):
                    break
                left = start
        yield left, right


def build_pieces(documents, method, units, scores=None, matched_units=None):
    pieces = []
    for doc in documents:
        key, text = doc["id"], doc["text"]
        units_for_doc = units.get(key, [])
        hard = doc["boundaries"] if method.protected else ()
        if method.kind == "topic":
            pieces.extend(Piece(key, spans[0][0], spans[-1][1], source_spans=spans)
                          for spans in topic_spans(text, units_for_doc, method.maximum))
            continue
        if method.kind == "semantic":
            source_scores = scores[key]
            spans = semantic_segments(text, units_for_doc, source_scores, method, hard)
            spans = merge_small(text, spans, units_for_doc, source_scores, method, hard)
            spans = add_overlap(text, spans, units_for_doc, method, hard)
        elif method.kind == "recursive_lines":
            spans = line_spans(text, 0, len(text), method.maximum, method.overlap)
        elif method.kind == "recursive_balanced":
            spans = balanced_spans(text, 0, len(text), method.maximum, method.overlap)
        elif method.kind == "fixed":
            spans = fixed_windows(text, 0, len(text), method.maximum, method.overlap)
        elif method.kind == "matched":
            regions = partition(0, len(text), iter(hard))
            spans = (span for left, right in regions
                     for span in pack_units(text, safe_units(text, matched_units[key, left, right], method.maximum),
                                            method.maximum, method.overlap))
        else:
            regions = blocks(doc) if method.kind == "structure" else [(0, len(text))]
            spans = (span for left, right in regions
                     for span in pack_units(text, natural_units(text, left, right, method.maximum),
                                            method.maximum, method.overlap))
        for left, right in spans:
            source = text[left:right]
            if source.strip():
                pieces.append(Piece(key, left + len(source) - len(source.lstrip()), left + len(source.rstrip())))
    return pieces


def piece_text(piece, documents):
    if piece.generated is not None:
        return piece.generated
    text = documents[piece.doc]["text"]
    return SEPARATOR.join(text[left:right] for left, right in piece.source_spans or ((piece.left, piece.right),))


def expanded(piece, units, width):
    if not width or piece.generated is not None or piece.source_spans or not units:
        return piece
    starts, ends = units
    first = max(0, min(len(starts) - 1, bisect_right(ends, piece.left)))
    last = max(first, bisect_left(starts, piece.right) - 1)
    return Piece(piece.doc, min(piece.left, starts[max(first - width, 0)]),
                 max(piece.right, ends[min(last + width, len(ends) - 1)]))


def uncovered(left, right, seen):
    for a, b in sorted(seen):
        if b <= left or a >= right:
            continue
        if a > left:
            yield left, a
        left = max(left, b)
    if left < right:
        yield left, right


def pack_context(pieces, documents, units, width=0, budget=2000, *, deduplicate=True):
    text, shown, seen = "", [], {}
    generated = set()
    for value in pieces:
        piece = expanded(value, units.get(value.doc), width)
        if piece.generated is None:
            used = seen.setdefault(piece.doc, [])
            origins = piece.source_spans or ((piece.left, piece.right),)
            spans = [span for left, right in origins for span in uncovered(left, right, used)] if deduplicate else origins
            candidates = [(a, b, documents[piece.doc]["text"][a:b]) for a, b in spans]
        else:
            identity = (piece.doc, piece.left, piece.right, piece.generated)
            if identity in generated:
                continue
            generated.add(identity)
            candidates = [(piece.left, piece.right, piece.generated)]
        for left, right, source in candidates:
            if not source.strip():
                continue
            prefix = text + "\n\n" if text else ""
            kept = token_prefix(prefix + source, budget)[len(prefix):]
            if not kept.strip():
                return {"text": text, "hits": shown, "tokens": token_count(text)}
            factual = piece.generated is None
            end = left + len(kept) if factual else right
            if factual:
                seen[piece.doc].append((left, end))
            shown.append({"doc": piece.doc, "left": left, "right": end, "verbatim": factual, "text": kept})
            text = prefix + kept
            if len(kept) < len(source):
                return {"text": text, "hits": shown, "tokens": token_count(text)}
    return {"text": text, "hits": shown, "tokens": token_count(text)}


def size_summary(pieces, documents):
    lengths = [token_count(piece_text(piece, documents)) for piece in pieces]
    q25, q75 = np.quantile(lengths, [0.25, 0.75])
    return {"chunks": len(lengths), "median_tokens": float(median(lengths)),
            "q25_tokens": float(q25), "q75_tokens": float(q75), "total_index_tokens": sum(lengths)}
