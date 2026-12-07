import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from . import chunking, full_test, models, page_chunking, page_dev, retrieval
from .chunking import SourceDocument, token_count
from .data import SEED, qasper_test
from .experiment import BUDGET, PROPOSITION_BLOCK_SIZE, get_chunks, proposition_block, query_text, save_chunks
from .io import read_json, write_json
from .metrics import search_scores
from .models import Embedder, release_cuda
from .page_chunking import group_propositions, grouped_semantic, semantic_profiles
from .proposition_filter import answers_for, locate_chunks
from .qasper_agentic import evaluate, matching_answers
from .recursive_benchmark import context_diagnostic, paired, paired_retrieval
from .retrieval import build_context

PROPOSITION = "proposition"
SEMANTIC = "semantic"
FAMILIES = (PROPOSITION, SEMANTIC)
WINDOWS = {PROPOSITION: (256, 512, 768, 1024), SEMANTIC: (384, 640, 1024)}


def candidate_name(family, maximum, within_page):
    base = "proposition_grouped" if family == PROPOSITION else "semantic_bounded"
    return f"{base}_{maximum}" + ("_pages" if within_page else "")


def index_stats(chunks):
    lengths = [token_count(c.text) for c in chunks]
    return {"chunk_count": len(chunks), "mean_chunk_tokens": mean(lengths),
            "median_chunk_tokens": float(np.median(lengths)), "max_chunk_tokens": max(lengths),
            "cross_page_fraction": mean(len({p for p, _, _ in c.parts}) > 1 for c in chunks)}


def dev_propositions(corpus, cache, device, model_cache):
    from .experiment import load_chunks

    path = cache / "proposition.chunks.json"
    if path.exists():
        return load_chunks(path)[0]
    atoms = []
    for offset in range(0, len(corpus), PROPOSITION_BLOCK_SIZE):
        members, _ = proposition_block(corpus[offset:offset + PROPOSITION_BLOCK_SIZE], model_cache, device)
        atoms.extend(members)
    save_chunks(path, atoms, {})
    return atoms


def dev_scores(chunks, q_vectors, questions, reference_pages, embed):
    stats = index_stats(chunks)
    vectors = embed([c.text for c in chunks])
    docs, pages = [], []
    for start in range(0, len(questions), full_test.RANKING_BATCH):
        batch = questions[start:start + full_test.RANKING_BATCH]
        similarities = q_vectors[start:start + len(batch)] @ vectors.T
        for q, scores in zip(batch, similarities, strict=True):
            context = build_context(chunks, np.argsort(-scores, kind="stable"), budget=BUDGET)
            predicted_sources = {hit["doc"] for hit in context["hits"]}
            predicted_pages = {(hit["doc"], pg) for hit in context["hits"] for pg in hit["pages"]}
            gold = {(q["doc_id"], pg) for pg in reference_pages[q["id"]]}
            docs.append(search_scores(predicted_sources, {q["doc_id"]})[2])
            pages.append(search_scores(predicted_pages, gold))
    precision, recall, f1 = (mean(v) for v in zip(*pages, strict=True))
    return {**stats, "document_f1": mean(docs), "page_precision": precision, "page_recall": recall, "page_f1": f1}


def tune(development, papers, cache, device, model_cache):
    lock = cache / "selected.json"
    if lock.exists():
        return read_json(lock)
    reference = full_test.annotated_pages(development, papers)
    questions = [q for q in full_test.questions_for_search(papers, development) if reference[q["id"]]]
    if not questions:
        raise ValueError("No development questions are aligned to PDF pages")
    print(f"Dev selection uses {len(questions)} page-labeled questions over {len(development)} PDFs", flush=True)
    corpus = [SourceDocument.from_record(record) for record in development]
    work = cache / "dev"
    candidates = {}
    settings = {}
    for family in FAMILIES:
        if family == PROPOSITION:
            baseline = dev_propositions(corpus, work, device, model_cache)
            embed = Embedder(device)
            q_vectors = embed([query_text(q) for q in questions])
            profiles = None
        else:
            baseline = get_chunks(SEMANTIC, corpus, work, device, embed)[0]
            profiles = semantic_profiles(corpus, embed)
        candidates[family] = {}
        scores_path = work / f"{family}.scores.json"
        finished = read_json(scores_path) if scores_path.exists() else {}
        if family not in finished:
            finished[family] = dev_scores(baseline, q_vectors, questions, reference, embed)
            write_json(scores_path, finished)
        candidates[family][family] = finished[family]
        for maximum, within_page in product(WINDOWS[family], (False, True)):
            name = candidate_name(family, maximum, within_page)
            settings[name] = {"family": family, "maximum": maximum, "within_page": within_page}
            if name not in finished:
                chunks = (group_propositions(baseline, maximum, within_page) if family == PROPOSITION
                          else grouped_semantic(corpus, profiles, maximum, within_page))
                finished[name] = dev_scores(chunks, q_vectors, questions, reference, embed)
                write_json(scores_path, finished)
            candidates[family][name] = {**settings[name], **finished[name]}
            print(f"Dev {name}: Page F1 {finished[name]['page_f1']:.4f}", flush=True)
    del embed
    release_cuda()
    chosen = {
        family: max(((name, row) for name, row in candidates[family].items() if name != family),
                    key=lambda item: (item[1]["page_f1"], item[1]["page_recall"],
                                      item[1]["document_f1"], item[0]))[0]
        for family in FAMILIES
    }
    print(f"Frozen chunkers: {chosen}", flush=True)
    result = {"articles": [d["id"] for d in development], "questions": len(questions),
              "candidates": candidates, "selected": {name: settings[name] for name in chosen.values()}}
    write_json(lock, result)
    return result


def build_test_indices(documents, selected, atoms, cache, device):
    corpus = [SourceDocument.from_record(d) for d in documents]
    indices = {}
    for name, cfg in selected.items():
        path = cache / f"{name}.chunks.json"
        if path.exists():
            from .experiment import load_chunks
            indices[name] = load_chunks(path)[1]
            continue
        start = perf_counter()
        if cfg["family"] == PROPOSITION:
            chunks = group_propositions(atoms, cfg["maximum"], cfg["within_page"])
        else:
            embed = Embedder(device)
            profiles = semantic_profiles(corpus, embed)
            del embed
            release_cuda()
            chunks = grouped_semantic(corpus, profiles, cfg["maximum"], cfg["within_page"])
        seconds = perf_counter() - start
        if {c.doc_id for c in chunks} != {d.id for d in corpus}:
            raise ValueError(f"{name} did not cover the full test corpus")
        indices[name] = {**index_stats(chunks), "chunking_seconds": seconds, **cfg}
        save_chunks(path, chunks, indices[name])
    return indices


def original_contexts(family, rows):
    path, = Path(".cache/full-test").glob(f"*/{family}.contexts.json")
    contexts = read_json(path)
    if contexts.keys() != rows.keys() or any(
        c["tokens"] != rows[qid][family]["context_tokens"] or
        sorted(page for doc, page in c["pages"] if doc == rows[qid]["doc_id"])
        != rows[qid][family]["pages_from_source_paper"]
        for qid, c in contexts.items()
    ):
        raise ValueError(f"Original {family} contexts do not match full_test.json")
    return contexts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/chunking-page-benchmark"))
    parser.add_argument("--dev-cache", type=Path, default=Path(".cache/chunking-page-dev"))
    parser.add_argument("--model-cache", type=Path, default=Path(".cache/ragbench"))
    parser.add_argument("--chunks", type=Path, help="Cached full-corpus Proposition chunks")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.74)
    torch.manual_seed(SEED)

    raw = args.data / "raw"
    papers = qasper_test(raw)
    document_path = args.data / "prepared/documents.json"
    documents = read_json(document_path)
    questions = full_test.questions_for_search(papers, documents)
    document_hash = hashlib.sha256(document_path.read_bytes()).hexdigest()
    baseline_path = args.results / "full_test.json"
    before = full_test.previous_predictions(baseline_path, questions, device, document_hash)
    baseline = read_json(baseline_path)
    rows = {r["question_id"]: r for r in baseline["predictions"]}
    development, dev_papers = page_dev.prepare(args.data, args.dev_cache)
    if papers.keys() & dev_papers.keys():
        raise ValueError("Development and official QASPER test article IDs overlap")
    count = read_json(args.results / "summary.json")["index"][PROPOSITION]["chunk_count"]
    index_hash, atoms = locate_chunks(args.chunks, documents, count)
    options = {**full_test.run_metadata(device), "documents_sha256": document_hash, "propositions_sha256": index_hash,
               "dev_documents_sha256": hashlib.sha256((args.dev_cache / "documents.json").read_bytes()).hexdigest()}
    signature = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for filename in (Path(__file__), Path(page_dev.__file__), Path(page_chunking.__file__),
                     Path(full_test.__file__), Path(models.__file__), Path(chunking.__file__), Path(retrieval.__file__)):
        signature.update(filename.read_bytes())
    cache = args.cache / signature.hexdigest()[:20]
    dev = tune(development, dev_papers, cache, device, args.model_cache)
    selected = dev["selected"]
    final = cache / "test"
    indices = build_test_indices(documents, selected, atoms, final, device)
    del atoms
    full_test.retrieve(documents, questions, final, device, tuple(selected), final)
    comparisons = {}
    original_by_family = {name: original_contexts(name, rows) for name in FAMILIES}
    for name, cfg in selected.items():
        family = cfg["family"]
        current = read_json(final / f"{name}.contexts.json")
        archive = original_by_family[family]
        reused = matching_answers(current, before, [Path(".cache/full-test"), Path(".cache/topic-based/full")])
        print(f"{name}: {len(reused)} identical contexts reused", flush=True)
        answers = answers_for(questions, final, device, name, reused)
        release_cuda()
        measured = evaluate(raw, papers, questions, rows, current, answers, strategy=name)
        predictions = list(rows.values())
        comparisons[name] = {
            "index": indices[name], "original": {**context_diagnostic(archive, predictions, family),
                                                "answer_f1": baseline["all"]["answer_f1"][family]},
            "metrics": {**measured, **context_diagnostic(current, predictions, name)},
            "retrieval_delta": paired_retrieval(predictions, current, archive),
            "answer_f1_delta": paired(predictions, name, family),
            "reused_answers": len(reused),
        }
        print(f"{name}: Page F1 {measured['page_f1']:.4f}, answer F1 {measured['answer_f1']:.4f}", flush=True)
    write_json(args.results / "page_chunking.json", {**options, "dev": dev, "test": comparisons,
        "predictions": {qid: {name: row[name] for name in selected} for qid, row in rows.items()}}, compact=True)


if __name__ == "__main__":
    main()
