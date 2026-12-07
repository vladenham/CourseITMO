import argparse
import hashlib
import json
import tarfile
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from . import chunking, extension, extension_chunking, full_test, models, recursive_variants, retrieval
from .chunking import (PARAGRAPH_BREAK, SourceDocument, fixed_windows, natural_units, pack_units,
                       token_count, verbatim_chunks)
from .data import SEED, qasper_test
from .experiment import load_chunks, query_text, save_chunks
from .extension import Bench, benchmark_set, evidence_hit
from .extension_chunking import BASE, RECURSIVE, Method
from .extension_data import CHECKSUMS
from .io import read_json, write_json
from .metrics import bootstrap_plan, paired_interval, search_scores
from .models import Answerer, Embedder, release_cuda
from .qasper_agentic import evaluate, matching_answers
from .recursive_variants import balanced_spans, line_spans

VARIANTS = (
    Method("recursive_lines_512_50", "recursive_lines", 512, 50),
    Method("recursive_balanced_512_0", "recursive_balanced", 512, 0),
    Method("recursive_balanced_512_50", "recursive_balanced", 512, 50),
    Method("recursive_balanced_512_128", "recursive_balanced", 512, 128),
    Method("recursive_balanced_384_64", "recursive_balanced", 384, 64),
    Method("recursive_balanced_768_96", "recursive_balanced", 768, 96),
)


def dev_run(data, raw, cache, device, test_document_ids):
    assets = data / "extension"
    dev_archive = assets / "raw/qasper-dev.tgz"
    if hashlib.sha256(dev_archive.read_bytes()).hexdigest() != CHECKSUMS[dev_archive.name]:
        raise ValueError("Unexpected QASPER development release")
    with tarfile.open(dev_archive) as archive:
        papers = json.load(archive.extractfile("qasper-dev-v0.3.json"))
    documents, questions = benchmark_set(
        read_json(assets / "labeled/documents.json"),
        read_json(assets / "labeled/questions.json"), ["papers"], "dev", 160, 0, "recursive-qasper-v1",
    )
    official = full_test.official_evaluator(raw)
    gold = official["get_answers_and_evidence"](papers, text_evidence_only=False)
    if {d["id"].removeprefix("papers:") for d in documents} != papers.keys() or papers.keys() & test_document_ids:
        raise ValueError("Tune on the full development corpus with no test articles")
    by_id = {q["question_id"]: q["question"].strip() for paper in papers.values() for q in paper["qas"]}
    titles = {doc["id"]: doc["title"] for doc in documents}
    for q in questions:
        question_id = q["id"].removeprefix("papers:")
        q["official_id"] = question_id
        q["query"] = query_text({"title": titles[q["doc_id"]], "question": by_id[question_id]})
    print(f"Dev: {len(documents)} articles, {len(questions)} questions", flush=True)
    embed = Embedder(device)
    bench = Bench(documents, questions, cache, device, embed)
    results = {}
    contexts = {}
    for method in (BASE, RECURSIVE, *VARIANTS):
        found = bench.retrieve(method, deduplicate=False)
        contexts[method.name] = found["contexts"]
        hits = [found["contexts"][q["id"]] for q in questions]
        results[method.name] = {
            "method": asdict(method), **found["index"],
            "complete_evidence": sum(evidence_hit(q, c) for q, c in zip(questions, hits, strict=True)),
            "document_f1": mean(search_scores({h["doc"] for h in c["hits"]}, {q["doc_id"]})[2]
                                for q, c in zip(questions, hits, strict=True)),
            "mean_context_tokens": mean(c["tokens"] for c in hits),
        }
    del bench, embed
    release_cuda()
    def evidence_rank(name):
        return -results[name]["complete_evidence"], -results[name]["document_f1"], name

    shortlisted = sorted((m.name for m in VARIANTS), key=evidence_rank)[:3]
    model = Answerer(device)
    shared = {}
    for name in (BASE.name, RECURSIVE.name, *shortlisted):
        answers = extension.generate(questions, contexts[name], model, cache, name, shared,
                                     instruction=full_test.INSTRUCTION)
        results[name]["answer_f1"] = mean(
            max(official["token_f1_score"](answers[q["id"]], ref["answer"]) for ref in gold[q["official_id"]])
            for q in questions
        )
        print(f"Dev {name}: answer F1 {results[name]['answer_f1']:.4f}", flush=True)
    del model
    release_cuda()
    winner = min(shortlisted, key=lambda name: (-results[name]["answer_f1"], *evidence_rank(name)))
    return {"questions": len(questions), "documents": len(documents), "question_ids": [q["official_id"] for q in questions],
            "results": results, "shortlist": shortlisted, "selected": winner}


def prepare_index(documents, method, cache):
    target = cache / f"{method.name}.chunks.json"
    if target.exists():
        return load_chunks(target)[1]
    chunks = []
    split = line_spans if method.kind == "recursive_lines" else balanced_spans
    started = perf_counter()
    for record in documents:
        doc = SourceDocument.from_record(record)
        chunks.extend(chunk for left, right in split(doc.text, 0, len(doc.text), method.maximum, method.overlap)
                      if (chunk := doc.chunk(left, right)).text)
    seconds = perf_counter() - started
    lengths = [token_count(chunk.text) for chunk in chunks]
    result = {"method": asdict(method), "chunking_seconds": seconds, "chunk_count": len(chunks),
              "mean_chunk_tokens": mean(lengths), "max_chunk_tokens": max(lengths),
              "over_limit_after_trim": sum(length > method.maximum for length in lengths)}
    save_chunks(target, chunks, result)
    return result


def paired_values(rows, delta):
    delta = np.asarray(delta)
    return {"paired_delta": float(delta.mean()), "ci_95": paired_interval(delta, bootstrap_plan(rows, SEED)),
            "better": int((delta > 1e-12).sum()), "worse": int((delta < -1e-12).sum()),
            "ties": int((np.abs(delta) <= 1e-12).sum())}


def paired(rows, strategy, control):
    return paired_values(rows, [r[strategy]["answer_f1"] - r[control]["answer_f1"] for r in rows])


def paired_retrieval(rows, contexts, original):
    document_delta, page_delta, page_rows = [], [], []
    for row in rows:
        qid, correct = row["question_id"], row["doc_id"]
        newer = {tuple(p) for p in contexts[qid]["pages"]}
        older = {tuple(p) for p in original[qid]["pages"]}
        new_doc = search_scores({doc for doc, _ in newer}, {correct})[2]
        old_doc = search_scores({doc for doc, _ in older}, {correct})[2]
        document_delta.append(new_doc - old_doc)
        if row["gold_pages"]:
            gold = {(correct, page) for page in row["gold_pages"]}
            page_delta.append(search_scores(newer, gold)[2] - search_scores(older, gold)[2])
            page_rows.append(row)
    return {"document_f1": paired_values(rows, document_delta), "page_f1": paired_values(page_rows, page_delta)}


def audit_spans(documents, method=None):
    lengths, overlaps = [], []
    paragraphs = 0
    cross_page = 0
    maximum = method.maximum if method is not None else 512
    started = perf_counter()
    for record in documents:
        doc = SourceDocument.from_record(record)
        text = doc.text
        end = len(text)
        if method is None:
            spans = fixed_windows(text, 0, end, 512, 50)
        elif method.kind == "recursive":
            spans = pack_units(text, natural_units(text, 0, end, 512), 512, 50)
        else:
            split = line_spans if method.kind == "recursive_lines" else balanced_spans
            spans = split(text, 0, end, method.maximum, method.overlap)
        paragraph_ends = {match.end() for match in PARAGRAPH_BREAK.finditer(text)}
        last = 0
        for left, right in spans:
            chunk = doc.chunk(left, right)
            if not chunk.text:
                continue
            if text[last:left].strip():
                raise ValueError(f"Uncovered source text in {doc.id}")
            if token_count(text[left:right]) > maximum:
                raise ValueError(f"Raw span exceeds the chunking limit in {doc.id}")
            lengths.append(token_count(chunk.text))
            cross_page += len(chunk.parts) > 1
            paragraphs += right != end and (right in paragraph_ends or bool(PARAGRAPH_BREAK.match(text, right)))
            if last:
                overlaps.append(token_count(text[left:last].strip()))
            last = right
        if text[last:].strip():
            raise ValueError(f"Uncovered end of source text in {doc.id}")
    return {
        "chunk_count": len(lengths), "mean_chunk_tokens": mean(lengths), "max_chunk_tokens": max(lengths),
        "over_limit_after_trim": sum(length > maximum for length in lengths), "cross_page_chunks": cross_page,
        "below_three_quarters": sum(length < maximum * 0.75 for length in lengths),
        "consecutive_pairs": len(overlaps), "zero_overlap": overlaps.count(0), "mean_overlap": mean(overlaps),
        "overlap_median": float(np.median(overlaps)), "paragraph_ends": paragraphs, "seconds": perf_counter() - started,
    }


def context_diagnostic(contexts, rows, name):
    source_hit, source_miss, page_hit, page_miss = [], [], [], []
    documents, pages = [], []
    for row in rows:
        context = contexts[row["question_id"]]
        found = {doc for doc, _ in context["pages"]}
        f1 = row[name]["answer_f1"]
        (source_hit if row["doc_id"] in found else source_miss).append(f1)
        documents.append(search_scores(found, {row["doc_id"]}))
        gold_pages = {(row["doc_id"], page) for page in row["gold_pages"]}
        if not gold_pages:
            continue
        found_pages = {tuple(p) for p in context["pages"]}
        (page_hit if gold_pages & found_pages else page_miss).append(f1)
        pages.append(search_scores(found_pages, gold_pages))
    summary = {f"{unit}_{metric}": mean(scores) for unit, values in (("document", documents), ("page", pages))
               for metric, scores in zip(("precision", "recall", "f1"), zip(*values), strict=True)}
    return {"mean_context_tokens": mean(c["tokens"] for c in contexts.values()),
            "mean_retrieved_documents": mean(len({doc for doc, _ in c["pages"]}) for c in contexts.values()),
            **summary, "page_f1_n": len(pages),
            **{group: {"n": len(scores), "answer_f1": mean(scores) if scores else None}
               for group, scores in (("paper_hit", source_hit), ("paper_miss", source_miss),
                                     ("page_hit", page_hit), ("page_miss", page_miss))}}


def score_test(raw, papers, questions, rows, documents, previous, cache, device, name, *,
               index_title=False):
    provenance = [Path(".cache/full-test"), Path(".cache/topic-based/full")]
    full_test.retrieve(documents, questions, cache, device, (name,), cache, index_title=index_title)
    release_cuda()
    contexts = read_json(cache / f"{name}.contexts.json")
    known = matching_answers(contexts, previous, provenance)
    print(f"Test {name}: {len(known)} answers reusable from identical contexts", flush=True)
    full_test.generate(questions, cache, device, (name,), {name: known})
    release_cuda()
    answers = {}
    for start in range(0, len(questions), full_test.ANSWER_BATCH):
        batch = read_json(cache / f"{name}.answers.{start:04}.json")
        if set(batch) != {q["id"] for q in questions[start:start + full_test.ANSWER_BATCH]}:
            raise ValueError(f"Invalid test answer batch at {start}")
        answers.update(batch)
    metrics = evaluate(raw, papers, questions, rows, contexts, answers, strategy=name)
    metrics["vs_original_recursive_512"] = paired(list(rows.values()), name, RECURSIVE.name)
    return contexts, metrics, len(known)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("results/full_test.json"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/recursive-ablation"))
    parser.add_argument("--out", type=Path, default=Path("results/recursive_ablation.json"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--title-control", action="store_true",
                        help="Measure the effect of indexing the article title with the original Recursive 512")
    args = parser.parse_args()
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.74)
    torch.manual_seed(SEED)
    raw = args.data / "raw"
    papers = qasper_test(raw)
    source = args.data / "prepared/documents.json"
    documents = read_json(source)
    questions = full_test.questions_for_search(papers, documents)
    document_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    settings = {**full_test.run_metadata(args.device), "documents_sha256": document_hash}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for module in (chunking, extension, extension_chunking, full_test, models, recursive_variants, retrieval):
        signature.update(Path(module.__file__).read_bytes())
    for path in (Path(__file__), args.data / "extension/labeled/documents.json",
                 args.data / "extension/labeled/questions.json"):
        signature.update(path.read_bytes())
    cache = args.cache / signature.hexdigest()[:20]
    if args.title_control:
        control = RECURSIVE.name + "_index_title"
        target = cache / "title-control" / f"{control}.chunks.json"
        if not target.exists():
            corpus = [SourceDocument.from_record(doc) for doc in documents]
            save_chunks(target, verbatim_chunks(RECURSIVE.name, corpus), {})
        previous = full_test.previous_predictions(args.baseline, questions, args.device, document_hash)
        rows = {r["question_id"]: r for r in read_json(args.baseline)["predictions"]}
        contexts, metrics, reused = score_test(raw, papers, questions, rows, documents, previous, target.parent,
                                               args.device, control, index_title=True)
        out = args.out if args.out != Path("results/recursive_ablation.json") else Path("results/recursive_title_control.json")
        write_json(out, {**settings, "indexed_prefix": "Paper: <title>", "original_strategy": RECURSIVE.name,
                         "metrics": metrics, "diagnostics": context_diagnostic(contexts, list(rows.values()), control),
                         "reused_answers": reused, "predictions": {qid: row[control] for qid, row in rows.items()}})
        print(f"Saved {out}, Answer F1 {metrics['answer_f1']:.4f}", flush=True)
        return
    locked = cache / "dev.json"
    if locked.exists():
        dev = read_json(locked)
    else:
        dev = dev_run(args.data, raw, cache / "dev", args.device, set(papers))
        write_json(locked, dev)
    method = Method(**dev["results"][dev["selected"]]["method"])
    print(f"Configuration frozen: {method.name}", flush=True)
    previous = full_test.previous_predictions(args.baseline, questions, args.device, document_hash)
    rows = {r["question_id"]: r for r in read_json(args.baseline)["predictions"]}
    test_cache = cache / "test"
    provenance = [Path(".cache/full-test"), Path(".cache/topic-based/full")]
    name = method.name
    index = prepare_index(documents, method, test_cache)
    contexts, metrics, reused = score_test(raw, papers, questions, rows, documents, previous, test_cache,
                                           args.device, name)
    audit = {BASE.name: audit_spans(documents), RECURSIVE.name: audit_spans(documents, RECURSIVE),
             name: audit_spans(documents, method)}
    diagnostics = {name: context_diagnostic(contexts, list(rows.values()), name)}
    for strategy in (BASE.name, RECURSIVE.name):
        for root in provenance:
            for path in sorted(root.glob(f"*/*{strategy}.contexts.json")):
                saved = read_json(path)
                if saved.keys() == rows.keys() and all(
                    ctx["tokens"] == rows[qid][strategy]["context_tokens"]
                    and sorted(page for doc, page in ctx["pages"] if doc == rows[qid]["doc_id"])
                    == rows[qid][strategy]["pages_from_source_paper"]
                    for qid, ctx in saved.items()
                ):
                    diagnostics[strategy] = context_diagnostic(saved, list(rows.values()), strategy)
                    if strategy == RECURSIVE.name:
                        metrics["paired_retrieval_vs_original"] = paired_retrieval(list(rows.values()), contexts, saved)
                    break
            if strategy in diagnostics:
                break
    write_json(args.out, {**settings, "dev": dev, "test": {"index": index, "metrics": metrics,
               "diagnostics": diagnostics, "audit": audit, "reused_answers": reused,
               "predictions": {qid: row[name] for qid, row in rows.items()}}})
    print(f"Saved {args.out}, Answer F1 {metrics['answer_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
