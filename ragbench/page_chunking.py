from itertools import groupby

import numpy as np

from .chunking import Chunk, SourceDocument, natural_units, sentence_spans, token_count


def group_propositions(atoms: list[Chunk], maximum: int, within_page: bool) -> list[Chunk]:
    groups = []
    for (doc_id, _), source in groupby(atoms, key=lambda a: (
        a.doc_id, tuple(sorted({page for page, _, _ in a.parts})) if within_page else ()
    )):
        text = ""
        parts = []
        for atom in source:
            separator = "\n" if text else ""
            if text and token_count(text + separator + atom.text) > maximum:
                groups.append(Chunk(doc_id, text, tuple(parts)))
                text, parts, separator = "", [], ""
            offset = len(text) + len(separator)
            parts.extend((page, left + offset, right + offset) for page, left, right in atom.parts)
            text += separator + atom.text
        if text:
            groups.append(Chunk(doc_id, text, tuple(parts)))
    return groups


def semantic_profiles(corpus: list[SourceDocument], embed):
    ordered = []
    geometry = {}
    for doc in corpus:
        spans = []
        page_runs = []
        for _, left, right in doc.pages:
            start = len(spans)
            for a, b in sentence_spans(doc.text, left, right):
                if doc.text[a:b].strip():
                    spans.extend(natural_units(doc.text, a, b, 256))
            if start < len(spans):
                page_runs.append((start, len(spans)))
        geometry[doc.id] = (spans, page_runs)
        ordered.extend(doc.text[a:b].strip() for a, b in spans)
    if not ordered:
        raise ValueError("No semantic units in the corpus")
    vectors = embed(ordered)
    results = {}
    position = 0
    for doc in corpus:
        units, page_runs = geometry[doc.id]
        n = len(units)
        cumulative = np.vstack((np.zeros((1, vectors.shape[1]), dtype=np.float32),
                                np.cumsum(vectors[position:position + n], axis=0)))
        splits = np.arange(1, n)
        before = cumulative[splits] - cumulative[np.maximum(0, splits - 3)]
        after = cumulative[np.minimum(n, splits + 3)] - cumulative[splits]
        denominator = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
        similarities = (before * after).sum(axis=1) / np.maximum(denominator, 1e-8)
        results[doc.id] = (units, page_runs, similarities)
        position += n
    return results


def semantic_windows(text, units, scores, first, stop, maximum):
    while first < stop:
        left = units[first][0]
        possible = []
        limit = first
        for end in range(first + 1, stop + 1):
            length = token_count(text[left:units[end - 1][1]])
            if length > maximum:
                break
            limit = end
            if end < stop and length * 4 >= maximum * 3:
                possible.append(end)
        if limit == first:
            raise ValueError("A semantic unit exceeded the maximum window")
        end = min(possible, key=lambda i: (scores[i - 1], -i)) if limit < stop and possible else limit
        yield left, units[end - 1][1]
        first = end


def grouped_semantic(corpus, profiles, maximum: int, within_page: bool) -> list[Chunk]:
    chunks = []
    for doc in corpus:
        units, pages, scores = profiles[doc.id]
        ranges = pages if within_page else [(0, len(units))]
        for first, stop in ranges:
            chunks.extend(doc.chunk(left, right) for left, right in
                          semantic_windows(doc.text, units, scores, first, stop, maximum))
    return chunks
