from collections import Counter

import numpy as np

from .data import contains_words, lexical_tokens

BASELINE = "fixed_512"
METRICS = (
    "page_precision", "page_recall", "page_f1", "document_precision", "document_recall", "document_f1",
    "answer_f1", "exact_match", "literal_grounding", "reference_visible",
)
CONTRASTS = (
    ("H1", "recursive_512", "answer_f1", 1),
    ("H2", "fixed_1024", "document_f1", 1),
    ("H3", "semantic", "page_recall", 1),
    ("H3", "semantic", "document_precision", -1),
    ("H3", "proposition", "page_recall", 1),
    ("H3", "proposition", "document_precision", -1),
)


def search_scores(retrieved: set, gold: set) -> tuple[float, float, float]:
    matches = len(retrieved & gold)
    precision = matches / len(retrieved) if retrieved else 0.0
    recall = matches / len(gold) if gold else 0.0
    total = len(retrieved) + len(gold)
    return precision, recall, 2 * matches / total if total else 0.0


def word_f1(answer: list[str], reference: list[str]) -> float:
    overlap = sum((Counter(answer) & Counter(reference)).values())
    return 2 * overlap / (len(answer) + len(reference)) if overlap else 0.0


def evaluate(query: dict, retrieval: dict, answer: str) -> dict:
    hits = retrieval["hits"]
    pages = {(hit["doc"], number) for hit in hits for number in hit["pages"]}
    documents = {hit["doc"] for hit in hits}
    gold_pages = {(query["doc_id"], page) for page in query["pages"]}
    page_metrics = search_scores(pages, gold_pages)
    doc_metrics = search_scores(documents, {query["doc_id"]})
    prediction = lexical_tokens(answer)
    references = [lexical_tokens(text) for text in query["answers"]]
    block_words = [lexical_tokens(block) for block in retrieval["blocks"]]
    abstained = not prediction or prediction == ["unknown"]
    exact = not abstained and any(prediction == reference for reference in references)
    answer_f1 = max(word_f1(prediction, reference) for reference in references) if not abstained else 0.0
    grounded = not abstained and any(contains_words(block, prediction) for block in block_words)
    visible = any(contains_words(block, reference) for block in block_words for reference in references)
    return {
        **dict(zip(METRICS, (*page_metrics, *doc_metrics, answer_f1, float(exact), float(grounded), float(visible)), strict=True)),
        "answer": answer, "context_tokens": retrieval["tokens"], "retrieved_chunks": len(hits),
        "retrieved_pages": sorted(pages), "retrieved_documents": sorted(documents), "abstained": abstained,
    }


def bootstrap_plan(queries: list[dict], seed: int, repeats: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    docs = sorted({query["doc_id"] for query in queries})
    index = {doc: i for i, doc in enumerate(docs)}
    groups = np.array([index[query["doc_id"]] for query in queries])
    sampled = np.random.default_rng(seed).integers(0, len(docs), size=(repeats, len(docs)))
    return groups, sampled


def paired_interval(differences: np.ndarray, plan: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    groups, sampled = plan
    sums = np.bincount(groups, weights=differences)
    counts = np.bincount(groups)
    means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def decision(interval: tuple[float, float], direction: int) -> str:
    lo, hi = sorted(value * direction for value in interval)
    if lo > 0:
        return "supported"
    if hi < 0:
        return "opposite"
    return "inconclusive"
