import argparse
import hashlib
import json
import runpy
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import chunking, experiment, models, retrieval, topic_chunking
from .chunking import STRATEGIES, SourceDocument
from .data import ARCHIVE, ARCHIVE_SHA256, SEED, evidence_location, fingerprint, qasper_test
from .experiment import BUDGET, get_chunks, load_chunks, query_text
from .io import read_json, write_json
from .metrics import BASELINE, bootstrap_plan, paired_interval
from .models import Answerer, Embedder, environment, release_cuda
from .retrieval import build_context

INITIAL_PAIR = (BASELINE, "recursive_512")
ANSWER_BATCH = 100
RANKING_BATCH = 32
INSTRUCTION = (
    "Answer the question about the named paper using only the supplied excerpts. "
    "For a yes/no question, answer Yes or No. Include all requested items for a list. "
    "For other questions, use a phrase or a concise explanation as needed. "
    "If the excerpts provide insufficient information, answer Unanswerable. "
    "Return only the answer in English."
)
MAX_NEW_TOKENS = 128


def questions_for_search(papers: dict, documents: list[dict]) -> list[dict]:
    if {doc["id"] for doc in documents} != set(papers) or len(documents) != len(papers):
        raise ValueError("This comparison requires the entire official test corpus")
    questions = [
        {"id": q["question_id"], "doc_id": doc["id"], "title": doc["title"], "question": q["question"].strip()}
        for doc in documents for q in papers[doc["id"]]["qas"]
    ]
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate QASPER question ID")
    return questions


def retrieve(
    documents: list[dict], questions: list[dict], cache: Path, device: str,
    strategies: tuple[str, ...], chunk_cache: Path | None, *, index_title: bool = False,
) -> None:
    missing = [strategy for strategy in strategies if not (cache / f"{strategy}.contexts.json").exists()]
    if not missing:
        return
    corpus = [SourceDocument.from_record(doc) for doc in documents]
    source_ids = {doc.id for doc in corpus}
    titles = {doc.id: doc.title.strip() for doc in corpus} if index_title else {}
    if "proposition" in missing and chunk_cache is None:
        get_chunks("proposition", corpus, cache, device)
    embed = Embedder(device)
    queries = embed([query_text(q) for q in questions])
    for strategy in missing:
        prepared = chunk_cache / f"{strategy}.chunks.json" if chunk_cache is not None else None
        if prepared is None or strategy == topic_chunking.TOPIC_BASED and not prepared.exists():
            chunks, _ = get_chunks(strategy, corpus, cache, device, embed)
        else:
            chunks, _ = load_chunks(prepared)
        if {chunk.doc_id for chunk in chunks} != source_ids:
            raise ValueError(f"{strategy}: chunk cache does not cover the official test corpus")
        texts = [f"Paper: {titles[chunk.doc_id]}\n\n{chunk.text}" for chunk in chunks] if index_title else [
            chunk.text for chunk in chunks
        ]
        vectors = embed(texts)
        contexts = {}
        for start in range(0, len(questions), RANKING_BATCH):
            batch = questions[start:start + RANKING_BATCH]
            similarities = queries[start:start + len(batch)] @ vectors.T
            for question, scores in zip(batch, similarities, strict=True):
                context = build_context(chunks, np.argsort(-scores, kind="stable"), budget=BUDGET)
                contexts[question["id"]] = {
                    "text": context["context"], "tokens": context["tokens"],
                    "pages": sorted({(hit["doc"], page) for hit in context["hits"] for page in hit["pages"]}),
                }
        write_json(cache / f"{strategy}.contexts.json", contexts, compact=True)
        print(f"{strategy}: retrieved context for {len(contexts)} questions", flush=True)


def generate(questions: list[dict], cache: Path, device: str, strategies: tuple[str, ...],
             known_answers: dict[str, dict[str, str]] | None = None) -> None:
    answerer = None
    for strategy in strategies:
        contexts = read_json(cache / f"{strategy}.contexts.json")
        known = (known_answers or {}).get(strategy, {})
        for start in range(0, len(questions), ANSWER_BATCH):
            batch = questions[start:start + ANSWER_BATCH]
            path = cache / f"{strategy}.answers.{start:04}.json"
            if path.exists():
                continue
            answers = {q["id"]: known[q["id"]] for q in batch if q["id"] in known}
            missing = [q for q in batch if q["id"] not in answers]
            if missing:
                if answerer is None:
                    answerer = Answerer(device)
                outputs = answerer.generate(
                    [query_text(q) for q in missing], [contexts[q["id"]]["text"] for q in missing],
                    instruction=INSTRUCTION, max_new_tokens=MAX_NEW_TOKENS,
                )
                answers.update((q["id"], answer) for q, answer in zip(missing, outputs, strict=True))
            write_json(path, answers)
            print(f"{strategy}: answered {start + len(batch)}/{len(questions)}", flush=True)


def annotated_pages(documents: list[dict], papers: dict) -> dict:
    pages = {}
    for doc in documents:
        normalized = [fingerprint(page) for page in doc["pages"]]
        locations = {}
        for q in papers[doc["id"]]["qas"]:
            gold = set()
            for record in q["answers"]:
                answer = record["answer"]
                if answer["unanswerable"] or not answer["evidence"]:
                    continue
                for passage in answer["evidence"]:
                    if passage not in locations:
                        locations[passage] = evidence_location(passage, normalized)[0]
                parts = [locations[passage] for passage in answer["evidence"]]
                if all(parts):
                    gold.update(page for part in parts for page in part)
            pages[q["question_id"]] = sorted(gold)
    return pages


def summarize(rows: list[dict], strategies: tuple[str, ...] = INITIAL_PAIR) -> dict:
    scores = {s: np.array([row[s]["answer_f1"] for row in rows]) for s in strategies}
    plan = bootstrap_plan(rows, SEED)
    comparisons = {}
    for strategy, values in scores.items():
        if strategy == BASELINE:
            continue
        delta = values - scores[BASELINE]
        comparisons[strategy] = {
            "paired_delta": float(delta.mean()), "ci_95": paired_interval(delta, plan),
            "better": int((delta > 1e-12).sum()), "worse": int((delta < -1e-12).sum()),
            "ties": int((np.abs(delta) <= 1e-12).sum()),
        }
    original = comparisons["recursive_512"]
    page_rows = [row for row in rows if row["gold_pages"]]
    return {
        "questions": len(rows), "documents": len({row["doc_id"] for row in rows}),
        "answer_f1": {s: float(values.mean()) for s, values in scores.items()},
        "paired_delta": original["paired_delta"], "ci_95": original["ci_95"],
        "recursive_better": original["better"], "fixed_better": original["worse"], "ties": original["ties"],
        "vs_fixed_512": comparisons,
        "questions_with_aligned_pages": len(page_rows),
        "hit_at_least_one_gold_page": {
            s: sum(bool(set(row["gold_pages"]) & set(row[s]["pages_from_source_paper"])) for row in page_rows)
            for s in strategies
        },
    }


def run_metadata(device: str) -> dict:
    return {
        "archive_sha256": ARCHIVE_SHA256, "environment": environment(device), "budget": BUDGET,
        "instruction": INSTRUCTION, "max_new_tokens": MAX_NEW_TOKENS, "bootstrap_seed": SEED,
    }


def previous_predictions(path: Path, questions: list[dict], device: str, documents_sha256: str) -> dict:
    result = read_json(path)
    if any(result.get(key) != value for key, value in run_metadata(device).items()):
        raise ValueError("The previous run used different settings")
    if result.get("documents_sha256", documents_sha256) != documents_sha256:
        raise ValueError("The previous run used different prepared documents")
    rows = result["predictions"]
    expected = {q["id"]: (q["doc_id"], q["question"]) for q in questions}
    observed = {r["question_id"]: (r["doc_id"], r["question"]) for r in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError("The previous run contains different questions")
    return {
        strategy: {row["question_id"]: row[strategy] for row in rows}
        for strategy in result["all"]["answer_f1"]
    }


def official_evaluator(raw: Path) -> dict:
    with tarfile.open(raw / ARCHIVE) as archive, TemporaryDirectory() as temp:
        path = Path(temp) / "qasper_evaluator.py"
        path.write_bytes(archive.extractfile("qasper_evaluator.py").read())
        return runpy.run_path(str(path))


def evaluate_full(
    raw: Path, documents: list[dict], papers: dict, questions: list[dict], short_ids: set,
    cache: Path, metadata: dict, out: Path, previous: dict,
) -> None:
    official = official_evaluator(raw)
    gold = official["get_answers_and_evidence"](papers, text_evidence_only=False)
    pages = annotated_pages(documents, papers)
    ids = {q["id"] for q in questions}
    if set(gold) != ids or not short_ids <= ids:
        raise ValueError("Question IDs differ between the test, annotations and diagnostic subset")
    rows = {
        q["id"]: {"question_id": q["id"], "doc_id": q["doc_id"], "question": q["question"],
                  "short_subset": q["id"] in short_ids, "gold_pages": pages[q["id"]],
                  "references": [r["answer"] for r in gold[q["id"]]]}
        for q in questions
    }
    for strategy in STRATEGIES:
        if strategy in previous:
            predictions = previous[strategy]
        else:
            contexts = read_json(cache / f"{strategy}.contexts.json")
            answers = {}
            for start in range(0, len(questions), ANSWER_BATCH):
                batch = read_json(cache / f"{strategy}.answers.{start:04}.json")
                if set(batch) != {q["id"] for q in questions[start:start + ANSWER_BATCH]}:
                    raise ValueError(f"Unexpected answer IDs for {strategy} at offset {start}")
                answers.update(batch)
            if set(contexts) != ids:
                raise ValueError(f"Incomplete retrieval for {strategy}")
            predictions = {
                qid: {
                    "answer": answers[qid], "context_tokens": context["tokens"],
                    "pages_from_source_paper": [page for doc, page in context["pages"] if doc == rows[qid]["doc_id"]],
                }
                for qid, context in contexts.items()
            }
        for qid, row in rows.items():
            prediction = predictions[qid]
            if not 0 < prediction["context_tokens"] <= BUDGET:
                raise ValueError(f"Invalid context length for {strategy} on {qid}")
            row[strategy] = {
                **prediction,
                "answer_f1": max(official["token_f1_score"](prediction["answer"], ref) for ref in row["references"]),
            }
        official_scores = official["evaluate"](
            gold, {qid: {"answer": p["answer"], "evidence": []} for qid, p in predictions.items()},
        )
        if official_scores["Missing predictions"] or not np.isclose(
            np.mean([r[strategy]["answer_f1"] for r in rows.values()]), official_scores["Answer F1"]
        ):
            raise ValueError("Per-question scores disagree with the official Answer F1")
    records = list(rows.values())
    write_json(out, {
        **metadata,
        "all": summarize(records, STRATEGIES),
        "short_subset": summarize([r for r in records if r["short_subset"]], STRATEGIES),
        "other_questions": summarize([r for r in records if not r["short_subset"]], STRATEGIES),
        "predictions": records,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/full-test"))
    parser.add_argument("--out", type=Path, default=Path("results/full_test.json"))
    parser.add_argument("--reuse-from", type=Path, help="Reuse predictions from a compatible published run")
    parser.add_argument("--chunk-cache", type=Path, help="Directory with prepared *.chunks.json for this corpus")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    torch.manual_seed(SEED)
    raw = args.data / "raw"
    papers = qasper_test(raw)
    doc_path = args.data / "prepared/documents.json"
    documents = read_json(doc_path)
    questions = questions_for_search(papers, documents)
    documents_sha256 = hashlib.sha256(doc_path.read_bytes()).hexdigest()
    metadata = {**run_metadata(device), "documents_sha256": documents_sha256}
    previous = previous_predictions(args.reuse_from, questions, device, documents_sha256) if args.reuse_from else {}
    remaining = tuple(strategy for strategy in STRATEGIES if strategy not in previous)
    signature = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for p in (Path(__file__), Path(chunking.__file__), Path(models.__file__), Path(retrieval.__file__),
              Path(experiment.__file__), Path(topic_chunking.__file__)):
        signature.update(p.read_bytes())
    signature.update(json.dumps(questions).encode())
    if args.chunk_cache:
        for strategy in remaining:
            prepared = args.chunk_cache / f"{strategy}.chunks.json"
            if strategy != topic_chunking.TOPIC_BASED or prepared.exists():
                signature.update(prepared.read_bytes())
    cache = args.cache / signature.hexdigest()[:20]
    print(f"{len(documents)} papers, {len(questions)} questions, cache {cache}", flush=True)
    if previous:
        print(f"Reusing predictions for {', '.join(previous)}", flush=True)
    retrieve(documents, questions, cache, device, remaining, args.chunk_cache)
    release_cuda()
    generate(questions, cache, device, remaining)
    release_cuda()
    short_ids = {q["id"] for q in read_json(args.data / "prepared/questions.json")}
    evaluate_full(raw, documents, papers, questions, short_ids, cache, metadata, args.out, previous)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
