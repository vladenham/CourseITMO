import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from . import chunking, extension_agentic, full_test
from .chunking import SourceDocument, adaptive_k, section_spans, token_count, verbatim_chunks
from .data import SEED, contains_words, lexical_tokens, qasper_test
from .experiment import BUDGET, load_chunks, save_chunks
from .io import read_json, write_json
from .metrics import BASELINE, search_scores
from .models import release_cuda

AGENTIC = "agentic"


def prepare_index(documents, cache, device):
    corpus = [SourceDocument.from_record(doc) for doc in documents]
    available = {choice.name for choice in extension_agentic.CHOICES.values()}
    inputs = [{"id": doc.id, "title": doc.title, "text": doc.text,
               "boundaries": [left for left, _ in section_spans(doc.text) if left]} for doc in corpus]
    routing = extension_agentic.frozen_routes(inputs, device, cache / "routes.json")
    alternatives = routing["decisions"][AGENTIC]
    if set(alternatives) != {doc.id for doc in corpus} or any(
        entry["method"] not in available for entry in alternatives.values()
    ):
        raise ValueError("The route list must cover the official QASPER corpus")
    target = cache / f"{AGENTIC}.chunks.json"
    if target.exists():
        _, index = load_chunks(target)
        if index["route_signature"] != routing["signature"]:
            raise ValueError("The cached chunks were prepared with a different router")
        return index
    started = perf_counter()
    chunks = [chunk for doc in corpus for chunk in verbatim_chunks(alternatives[doc.id]["method"], [doc])]
    split_seconds = perf_counter() - started
    lengths = [token_count(chunk.text) for chunk in chunks]
    route_seconds = routing["seconds"][AGENTIC]
    index = {
        "route_signature": routing["signature"], "routes": dict(Counter(r["method"] for r in alternatives.values())),
        "fallbacks": sum(r["fallback"] for r in alternatives.values()), "router": routing["config"],
        "route_seconds": route_seconds, "split_seconds": split_seconds, "chunking_seconds": route_seconds + split_seconds,
        "chunk_count": len(chunks), "mean_chunk_tokens": mean(lengths), "adaptive_k": adaptive_k(lengths, BUDGET),
    }
    save_chunks(target, chunks, index)
    return index


def matching_answers(contexts, previous, cache_roots):
    answers = {}
    for root in cache_roots:
        for path in sorted(root.glob(f"*/*.contexts.json")):
            method = path.name.removesuffix(".contexts.json")
            if method not in previous:
                continue
            saved = read_json(path)
            if saved.keys() != contexts.keys():
                continue
            for qid, context in contexts.items():
                if qid in answers:
                    continue
                old = saved[qid]
                prediction = previous[method][qid]
                if old["text"] == context["text"] and old["tokens"] == prediction["context_tokens"]:
                    answers[qid] = prediction["answer"]
    return answers


def evaluate(raw, papers, questions, rows, contexts, answers, *, strategy=AGENTIC):
    official = full_test.official_evaluator(raw)
    gold = official["get_answers_and_evidence"](papers, text_evidence_only=False)
    if contexts.keys() != answers.keys() or answers.keys() != gold.keys():
        raise ValueError("Incomplete coverage of official QASPER questions")
    documents, pages, support = [], [], []
    for q in questions:
        identifier = q["id"]
        row = rows[identifier]
        reference = [r["answer"] for r in gold[identifier]]
        if reference != row["references"]:
            raise ValueError("The baseline used different answer references")
        context = contexts[identifier]
        if not 0 < context["tokens"] <= BUDGET:
            raise ValueError("A context exceeded the shared token budget")
        hits = {(doc, page) for doc, page in context["pages"]}
        documents.append(search_scores({doc for doc, _ in hits}, {q["doc_id"]})[2])
        if row["gold_pages"]:
            pages.append(search_scores(hits, {(q["doc_id"], page) for page in row["gold_pages"]})[2])
        answer = answers[identifier]
        words = lexical_tokens(answer)
        if any(lexical_tokens(ref) not in (["unanswerable"], []) for ref in reference):
            support.append(bool(words) and words not in (["unanswerable"], ["unknown"]) and
                           contains_words(lexical_tokens(context["text"]), words))
        row[strategy] = {
            "answer": answer, "context_tokens": context["tokens"],
            "pages_from_source_paper": sorted(page for doc, page in hits if doc == q["doc_id"]),
            "answer_f1": max(official["token_f1_score"](answer, ref) for ref in reference),
        }
    published = full_test.summarize(list(rows.values()), (BASELINE, "recursive_512", strategy))
    overall = official["evaluate"](gold, {qid: {"answer": a, "evidence": []} for qid, a in answers.items()})
    if overall["Missing predictions"] or not np.isclose(published["answer_f1"][strategy], overall["Answer F1"]):
        raise ValueError(f"{strategy}: F1 disagrees with the official evaluator")
    return {
        "questions": len(questions), "answer_f1": published["answer_f1"][strategy],
        "document_f1": mean(documents), "page_f1": mean(pages), "page_f1_n": len(pages),
        "hit_at_least_one_gold_page": published["hit_at_least_one_gold_page"][strategy],
        "literal_grounding": mean(support), "literal_grounding_n": len(support),
        "vs_fixed_512": published["vs_fixed_512"][strategy],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("results/full_test.json"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/qasper-agentic"))
    parser.add_argument("--reuse-contexts", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=Path("results/qasper_agentic.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.74)
    torch.manual_seed(SEED)
    raw = args.data / "raw"
    papers = qasper_test(raw)
    source = args.data / "prepared/documents.json"
    documents = read_json(source)
    questions = full_test.questions_for_search(papers, documents)
    document_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    previous = full_test.previous_predictions(args.baseline, questions, device, document_hash)
    baseline = read_json(args.baseline)
    settings = {**full_test.run_metadata(device), "documents_sha256": document_hash}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for module in (chunking, full_test, extension_agentic):
        signature.update(Path(module.__file__).read_bytes())
    signature.update(Path(__file__).read_bytes())
    cache = args.cache / signature.hexdigest()[:20]
    print(f"{len(documents)} articles, {len(questions)} questions", flush=True)
    index = prepare_index(documents, cache, device)
    print(f"Routing: {index['routes']}; {index['chunking_seconds']:.1f} seconds including splitting", flush=True)
    full_test.retrieve(documents, questions, cache, device, (AGENTIC,), cache)
    release_cuda()
    contexts = read_json(cache / f"{AGENTIC}.contexts.json")
    known = matching_answers(contexts, previous, args.reuse_contexts)
    print(f"{len(known)} answers reusable from identical contexts", flush=True)
    full_test.generate(questions, cache, device, (AGENTIC,), {AGENTIC: known})
    release_cuda()
    answers = {}
    for start in range(0, len(questions), full_test.ANSWER_BATCH):
        batch = read_json(cache / f"{AGENTIC}.answers.{start:04}.json")
        if set(batch) != {q["id"] for q in questions[start:start + full_test.ANSWER_BATCH]}:
            raise ValueError(f"Unexpected answer IDs for Agentic Routing at offset {start}")
        answers.update(batch)
    rows = {r["question_id"]: r for r in baseline["predictions"]}
    metrics = evaluate(raw, papers, questions, rows, contexts, answers)
    write_json(args.out, {**settings, "index": index, "metrics": metrics})
    print(f"Saved {args.out}, Answer F1 {metrics['answer_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
