import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import diagnose, full_test
from .chunking import token_count
from .data import SEED, contains_words, lexical_tokens
from .experiment import BUDGET, load_chunks, query_text
from .extension import Bench, automatic_scores, generate
from .extension_chunking import Method
from .extension_data import DOMAINS
from .io import read_json, write_json
from .metrics import METRICS, bootstrap_plan, evaluate, paired_interval
from .models import Answerer, Embedder, environment, release_cuda
from .recursive_benchmark import prepare_index
from .retrieval import build_context


def short_contexts(documents, questions, method, folder, device):
    file = folder / "short_contexts.json"
    if file.exists():
        return read_json(file)
    stats = prepare_index(documents, method, folder)
    chunks, _ = load_chunks(folder / f"{method.name}.chunks.json")
    k = max(1, round(BUDGET / stats["mean_chunk_tokens"]))
    source_by_title = {doc["title"].strip(): doc["id"] for doc in documents}
    if len(source_by_title) != len(documents):
        raise ValueError("The known-article lookup requires unique titles")
    embed = Embedder(device)
    q_vectors = embed([query_text(q) for q in questions])
    vectors = embed([c.text for c in chunks])
    del embed
    release_cuda()
    contexts = {"adaptive": [], "strict": [], "known_article_strict": []}
    for q, scores in zip(questions, q_vectors @ vectors.T, strict=True):
        rank = np.argsort(-scores, kind="stable")
        known = [i for i in rank if chunks[i].doc_id == source_by_title[q["title"].strip()]]
        contexts["adaptive"].append(build_context(chunks, rank, k=k))
        contexts["strict"].append(build_context(chunks, rank, budget=BUDGET))
        contexts["known_article_strict"].append(build_context(chunks, known, budget=BUDGET))
    result = {"index": stats, "contexts": contexts}
    write_json(file, result, compact=True)
    return result


def short_run(questions, found, folder, device):
    ids = {q["id"] for q in questions}
    with Path("results/per_question.csv").open(encoding="utf-8-sig", newline="") as file:
        controls = {(r["mode"], r["question_id"]): float(r["answer_f1"])
                    for r in csv.DictReader(file) if r["strategy"] == "fixed_512"}
    if any({qid for m, qid in controls if m == mode} != ids for mode in ("adaptive", "strict")):
        raise ValueError("The earlier Fixed 512 run used a different short-answer selection")
    model = Answerer(device)
    queries = [query_text(q) for q in questions]
    plan = bootstrap_plan(questions, SEED)
    result = {}
    contexts_by_mode = {**found["contexts"], "extractive_prompt_strict": found["contexts"]["strict"]}
    for name, contexts in contexts_by_mode.items():
        prompts = [f"{q}\n{diagnose.EXTRACTIVE_INSTRUCTION}" for q in queries] if name == "extractive_prompt_strict" else queries
        predictions = []
        for start in range(0, len(questions), 100):
            batch = contexts[start:start + 100]
            checkpoint = folder / f"{name}-{start:04}.json"
            if checkpoint.exists():
                values = read_json(checkpoint)
            else:
                values = model.generate(prompts[start:start + 100], [row["context"] for row in batch])
                write_json(checkpoint, values)
            predictions.extend(values)
        rows = [{"question_id": q["id"], **evaluate(q, ctx, ans)}
                for q, ctx, ans in zip(questions, contexts, predictions, strict=True)]
        summary = {**diagnose.summarize(rows), **{m: mean(r[m] for r in rows) for m in METRICS}}
        if name in {"adaptive", "strict"}:
            delta = np.array([r["answer_f1"] - controls[name, r["question_id"]] for r in rows])
            summary["vs_fixed_512"] = {"delta": float(delta.mean()), "ci_95": paired_interval(delta, plan)}
        result[name] = {"metrics": summary, "predictions": rows}
        print(f"QASPER 397 / {name}: F1 {summary['answer_f1']:.4f}", flush=True)
    chunks, _ = load_chunks(folder / f"{found['index']['method']['name']}.chunks.json")
    lengths = [token_count(chunk.text) for chunk in chunks]
    return {"index": {**found["index"], "adaptive_k": max(1, round(BUDGET / mean(lengths))),
                      "median_chunk_tokens": float(np.median(lengths)),
                      "p90_chunk_tokens": float(np.quantile(lengths, 0.9))},
            "modes": result}


def extension_run(method, folder, device):
    root = Path("data/extension/labeled")
    selection = read_json(Path("results/extension/compact_selection.json"))
    docs = read_json(root / "documents.json")
    questions = {q["id"]: q for q in read_json(root / "questions.json")}
    subsets = {domain: ([docs[key] for key in selection[domain]["documents"]],
                        [questions[key] for key in selection[domain]["questions"]]) for domain in DOMAINS}
    subsets["mixed"] = ([d for ds, _ in subsets.values() for d in ds],
                        [q for _, qs in subsets.values() for q in qs])
    reference = Path(".cache/extension/one-hour")
    embed = Embedder(device)
    found = {}
    for name, (ds, qs) in subsets.items():
        bench = Bench(ds, qs, folder / name, device, embed)
        old = read_json(reference / "test" / name / "fixed_512.retrieval.json")
        if old["settings"]["signature"] != bench.signature:
            raise ValueError(f"{name}: earlier retrieval used different documents or questions")
        found[name] = bench.retrieve(method)
    del bench, embed
    release_cuda()
    model = Answerer(device)
    shared = {}
    saved = reference / "per_question.json"
    if saved.exists():
        shared = {(row["query"], row["context"]["text"]): row["answer"] for row in read_json(saved)
                  if row["domain"] in subsets}
    result = {}
    for name, (_, qs) in subsets.items():
        contexts = found[name]["contexts"]
        predictions = generate(qs, contexts, model, folder / name, method.name, shared)
        rows = []
        for q in qs:
            answer, context = predictions[q["id"]], contexts[q["id"]]
            words = lexical_tokens(answer)
            literal = None if q["unanswerable"] else (
                bool(words) and words not in (["unanswerable"], ["unknown"]) and
                contains_words(lexical_tokens(context["text"]), words)
            )
            rows.append({"question_id": q["id"], "answer": answer, "context_tokens": context["tokens"],
                         "literal_grounding": literal, **automatic_scores(q, context, answer)})
        if any(not 0 < row["context_tokens"] <= BUDGET for row in rows):
            raise ValueError(f"Outside the context budget in {name}")
        result[name] = {
            "questions": len(rows), **found[name]["index"],
            "answer_f1": mean(r["answer_f1"] for r in rows),
            "document_f1": mean(r["document_f1"] for r in rows if r["document_f1"] is not None),
            "complete_evidence": sum(r["complete_evidence"] is True for r in rows),
            "evidence_questions": sum(r["complete_evidence"] is not None for r in rows),
            "literal_grounding": mean(r["literal_grounding"] for r in rows if r["literal_grounding"] is not None),
            "predictions": rows,
        }
        print(f"{name} / {method.name}: F1 {result[name]['answer_f1']:.4f}", flush=True)
    result["across_domains"] = {
        **{field: mean(result[d][field] for d in DOMAINS) for field in ("answer_f1", "document_f1")},
        **{field: sum(result[d][field] for d in DOMAINS) for field in ("questions", "complete_evidence",
                        "evidence_questions", "chunks", "total_index_tokens")},
        "literal_grounding": mean(row["literal_grounding"] for d in DOMAINS
                                  for row in result[d]["predictions"] if row["literal_grounding"] is not None),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/recursive-comparisons"))
    parser.add_argument("--out", type=Path, default=Path("results/recursive_comparisons.json"))
    args = parser.parse_args()
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.74)
    ablation = read_json(Path("results/recursive_ablation.json"))
    method = Method(**ablation["test"]["index"]["method"])
    article_path = Path("data/prepared/documents.json")
    questions_path = Path("data/prepared/questions.json")
    if (full_test.run_metadata(device) != {key: ablation[key] for key in full_test.run_metadata(device)}
            or hashlib.sha256(article_path.read_bytes()).hexdigest() != ablation["documents_sha256"]):
        raise ValueError("The recursive ablation used a different corpus or runtime")
    signature = hashlib.sha256()
    for path in (Path(__file__), article_path, questions_path, Path("results/recursive_ablation.json"),
                 Path("results/extension/compact_selection.json")):
        signature.update(path.read_bytes())
    cache = args.cache / signature.hexdigest()[:20]
    documents, questions = read_json(article_path), read_json(questions_path)
    found = short_contexts(documents, questions, method, cache / "short", device)
    short = short_run(questions, found, cache / "short", device)
    release_cuda()
    extension = extension_run(method, cache / "extension", device)
    write_json(args.out, {"method": ablation["test"]["index"]["method"], "environment": environment(device),
                         "qasper_short": short, "extension": extension}, compact=True)


if __name__ == "__main__":
    main()
