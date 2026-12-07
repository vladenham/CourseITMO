import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import chunking, full_test, models, retrieval
from .chunking import token_count
from .data import SEED, qasper_test
from .experiment import BUDGET, load_chunks, query_text
from .io import read_json, write_json
from .models import Embedder, release_cuda
from .qasper_agentic import evaluate
from .recursive_benchmark import context_diagnostic, paired, paired_retrieval
from .retrieval import build_context

REPLAY = "proposition_replay"
LEADING = "proposition_first_source"
NAMED = "proposition_named_source"
MODES = (REPLAY, NAMED, LEADING)


def title_key(title: str) -> str:
    return " ".join(title.casefold().split())


def source_by_title(documents: list[dict]) -> dict[str, str]:
    titles = [(title_key(doc["title"]), doc["id"]) for doc in documents]
    counts = Counter(title for title, _ in titles)
    return {title: doc_id for title, doc_id in titles if title and counts[title] == 1}


def keep_source(context: dict, doc_id: str) -> dict:
    kept = [(hit, block) for hit, block in zip(context["hits"], context["blocks"], strict=True)
            if hit["doc"] == doc_id]
    text = "\n\n".join(block for _, block in kept)
    return {"context": text, "hits": [hit for hit, _ in kept], "tokens": token_count(text)}


def context_record(context: dict) -> dict:
    return {"text": context["context"], "tokens": context["tokens"],
            "pages": sorted({(hit["doc"], page) for hit in context["hits"] for page in hit["pages"]}),
            "chunks": len(context["hits"])}


def locate_chunks(explicit: Path | None, documents: list[dict], count: int):
    source_ids = {d["id"] for d in documents}
    paths = [explicit] if explicit is not None else sorted(Path(".cache/ragbench").glob("*/proposition.chunks.json"))
    candidates = {}
    for path in paths:
        chunks, _ = load_chunks(path)
        if len(chunks) == count and {c.doc_id for c in chunks} == source_ids:
            candidates[hashlib.sha256(path.read_bytes()).hexdigest()] = (path, chunks)
    if len(candidates) != 1:
        raise ValueError("Supply the original full QASPER index explicitly with --chunks")
    (digest, (path, chunks)), = candidates.items()
    print(f"Using {len(chunks)} cached propositions from {path}", flush=True)
    return digest, chunks


def prepare_contexts(documents, queries, chunks, cache, device):
    targets = {mode: cache / f"{mode}.contexts.json" for mode in MODES}
    stats = cache / "retrieval.json"
    if stats.exists() and all(path.exists() for path in targets.values()):
        return {name: read_json(path) for name, path in targets.items()}, read_json(stats)

    lookup = source_by_title(documents)
    embed = Embedder(device)
    representations = embed([query_text(q) for q in queries])
    vectors = embed([c.text for c in chunks])
    del embed
    release_cuda()
    results = {mode: {} for mode in MODES}
    exact_titles, below_cutoff = 0, 0
    for start in range(0, len(queries), full_test.RANKING_BATCH):
        batch = queries[start:start + full_test.RANKING_BATCH]
        similarities = representations[start:start + len(batch)] @ vectors.T
        for q, scores in zip(batch, similarities, strict=True):
            ranking = np.argsort(-scores, kind="stable")
            original = build_context(chunks, ranking, budget=BUDGET)
            leading_id = original["hits"][0]["doc"]
            named_id = lookup.get(title_key(q["title"]))
            exact_titles += named_id is not None
            leading = keep_source(original, leading_id)
            named = keep_source(original, named_id) if named_id is not None else leading
            if named_id is not None and not named["hits"]:
                # The requested article is known, but its best match is below the shortlist.
                best = next(i for i in ranking if chunks[i].doc_id == named_id)
                named = build_context(chunks, [best], budget=BUDGET)
                below_cutoff += 1
            for mode, context in ((REPLAY, original), (NAMED, named), (LEADING, leading)):
                assert 0 < context["tokens"] <= BUDGET
                results[mode][q["id"]] = context_record(context)
        if start % 320 == 0:
            print(f"Retrieved {start + len(batch)}/{len(queries)} questions", flush=True)
    audit = {"exact_title_matches": exact_titles, "named_source_below_shortlist": below_cutoff,
             "leading_and_named_same_context": sum(results[LEADING][qid]["text"] == c["text"]
                                                   for qid, c in results[NAMED].items())}
    for mode, path in targets.items():
        write_json(path, results[mode], compact=True)
    write_json(stats, audit)
    return results, audit


def answers_for(queries, cache, device, mode, reusable):
    full_test.generate(queries, cache, device, (mode,), {mode: reusable})
    predictions = {}
    for start in range(0, len(queries), full_test.ANSWER_BATCH):
        batch = read_json(cache / f"{mode}.answers.{start:04}.json")
        if set(batch) != {q["id"] for q in queries[start:start + full_test.ANSWER_BATCH]}:
            raise ValueError(f"{mode}: answer batch has different question IDs")
        predictions.update(batch)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--chunks", type=Path, help="Cached full-corpus Proposition chunks from the original run")
    parser.add_argument("--baseline-contexts", type=Path, help="Cached unfiltered contexts accompanying full_test.json")
    parser.add_argument("--cache", type=Path, default=Path(".cache/proposition-filter"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.74)
    torch.manual_seed(SEED)

    raw = args.data / "raw"
    papers = qasper_test(raw)
    source = args.data / "prepared/documents.json"
    documents = read_json(source)
    queries = full_test.questions_for_search(papers, documents)
    document_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    baseline_path = args.results / "full_test.json"
    previous = full_test.previous_predictions(baseline_path, queries, device, document_hash)["proposition"]
    rows = {r["question_id"]: r for r in read_json(baseline_path)["predictions"]}
    original_path = args.baseline_contexts
    if original_path is None:
        original_path, = Path(".cache/full-test").glob("*/proposition.contexts.json")
    original = read_json(original_path)
    if original.keys() != previous.keys() or any(
        c["tokens"] != previous[qid]["context_tokens"] or
        sorted(p for doc, p in c["pages"] if doc == rows[qid]["doc_id"]) != previous[qid]["pages_from_source_paper"]
        for qid, c in original.items()
    ):
        raise ValueError("The saved contexts disagree with the original Proposition run")
    count = read_json(args.results / "summary.json")["index"]["proposition"]["chunk_count"]
    index_hash, chunks = locate_chunks(args.chunks, documents, count)
    settings = {**full_test.run_metadata(device), "documents_sha256": document_hash, "chunks_sha256": index_hash}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in (Path(__file__), Path(chunking.__file__), Path(full_test.__file__),
                 Path(models.__file__), Path(retrieval.__file__)):
        signature.update(path.read_bytes())
    cache = args.cache / signature.hexdigest()[:20]
    contexts, audit = prepare_contexts(documents, queries, chunks, cache, device)
    del chunks
    shared = {(qid, c["text"]): previous[qid]["answer"] for qid, c in original.items()}
    result = {}
    for mode in MODES:
        current = contexts[mode]
        reused = {qid: shared[qid, c["text"]] for qid, c in current.items() if (qid, c["text"]) in shared}
        print(f"{mode}: reusing {len(reused)}/{len(queries)} identical contexts", flush=True)
        answers = answers_for(queries, cache, device, mode, reused)
        shared.update(((qid, current[qid]["text"]), answer) for qid, answer in answers.items())
        release_cuda()
        metrics = evaluate(raw, papers, queries, rows, current, answers, strategy=mode)
        result[mode] = {
            **metrics, **context_diagnostic(current, list(rows.values()), mode),
            "mean_context_chunks": mean(c["chunks"] for c in current.values()),
            "reused_answers": len(reused),
        }
        if mode != REPLAY:
            result[mode]["vs_unfiltered_answer_f1"] = paired(list(rows.values()), mode, REPLAY)
            result[mode]["vs_unfiltered_retrieval"] = paired_retrieval(list(rows.values()), current, contexts[REPLAY])
        print(f"{mode}: Answer F1 {metrics['answer_f1']:.4f}, "
              f"Doc precision {result[mode]['document_precision']:.4f}, "
              f"Page precision {result[mode]['page_precision']:.4f}", flush=True)
    audit["replayed_contexts_matching_published"] = sum(
        c["text"] == original[qid]["text"] and
        {tuple(page) for page in c["pages"]} == {tuple(page) for page in original[qid]["pages"]}
        for qid, c in contexts[REPLAY].items()
    )
    write_json(args.results / "proposition_filter.json", {
        **settings, "audit": audit, "metrics": result,
        "predictions": {qid: {mode: row[mode] for mode in MODES} for qid, row in rows.items()},
    }, compact=True)


if __name__ == "__main__":
    main()
