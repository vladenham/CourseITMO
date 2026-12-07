import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .chunking import Chunk, SourceDocument, verbatim_chunks
from .data import PLACEHOLDER, SEED, clean, qasper_test
from .experiment import BUDGET, cache_key, query_text
from .io import read_json, write_json
from .metrics import bootstrap_plan, evaluate, paired_interval
from .models import Answerer, Embedder, environment, release_cuda
from .retrieval import build_context

STRATEGY = "recursive_512"
EXTRACTIVE_INSTRUCTION = (
    "Copy the shortest span from the excerpts that directly answers the question. "
    "Preserve names, numbers, and units. Give only that span."
)


def previous_answers(path: Path, questions: list[dict]) -> dict:
    settings = {
        (STRATEGY, "adaptive"): "full_index_adaptive",
        (STRATEGY, "strict"): "full_index_strict",
    }
    by_setting = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = settings.get((row["strategy"], row["mode"]))
            if name is None:
                continue
            question_id = row["question_id"]
            if question_id in by_setting[name]:
                raise ValueError(f"Duplicate prediction for {question_id} in {name}")
            by_setting[name][question_id] = {
                "question_id": question_id, "answer": row["answer"], "abstained": row["abstained"] == "True",
                **{metric: float(row[metric]) for metric in ("answer_f1", "exact_match", "reference_visible", "page_recall")},
                "context_tokens": int(row["context_tokens"]),
            }
    question_ids = {question["id"] for question in questions}
    for name in settings.values():
        if set(by_setting[name]) != question_ids:
            raise ValueError(f"Saved predictions and prepared questions differ in {name}")
    return {name: [by_setting[name][q["id"]] for q in questions] for name in settings.values()}


def search_contexts(
    papers: list[dict], questions: list[dict], device: str, saved_contexts: list[dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    documents = [SourceDocument.from_record(paper) for paper in papers]
    by_title = {document.title.strip(): document.id for document in documents}
    if len(by_title) != len(documents):
        raise ValueError("The known-article lookup requires unique titles")
    chunks = verbatim_chunks(STRATEGY, documents)
    indices = defaultdict(list)
    for index, chunk in enumerate(chunks):
        indices[chunk.doc_id].append(index)
    embed = Embedder(device)
    query_vectors = embed([query_text(question) for question in questions])
    chunk_vectors = embed([chunk.text for chunk in chunks])
    similarities = query_vectors @ chunk_vectors.T
    del embed
    release_cuda()
    full_index = [] if saved_contexts is None else saved_contexts
    known_article = []
    for question, scores in zip(questions, similarities, strict=True):
        if saved_contexts is None:
            ranking = np.argsort(-scores, kind="stable")
            full_index.append(build_context(chunks, ranking, budget=BUDGET))
        eligible = np.array(indices[by_title[question["title"].strip()]], dtype=np.intp)
        ranked = eligible[np.argsort(-scores[eligible], kind="stable")]
        known_article.append(build_context(chunks, ranked, budget=BUDGET))
    return full_index, known_article


def oracle_contexts(papers: list[dict], questions: list[dict], data: Path) -> tuple[list[dict], list[dict]]:
    pages_by_document = {paper["id"]: paper["pages"] for paper in papers}
    raw = qasper_test(data / "raw")
    pages, passages = [], []
    for question in questions:
        doc_id = question["doc_id"]
        page_chunks = []
        for page in question["pages"]:
            text = pages_by_document[doc_id][page - 1]
            page_chunks.append(Chunk(doc_id, text, ((page, 0, len(text)),)))
        pages.append(build_context(page_chunks, range(len(page_chunks)), budget=BUDGET))

        source_question = next(row for row in raw[doc_id]["qas"] if row["question_id"] == question["id"])
        selected = {annotation["id"] for annotation in question["annotations"]}
        evidence = dict.fromkeys(
            clean(PLACEHOLDER.sub("", text))
            for record in source_question["answers"] if record["annotation_id"] in selected
            for text in record["answer"]["evidence"]
        )
        passage_chunks = [Chunk(doc_id, text, ()) for text in evidence if text]
        passages.append(build_context(passage_chunks, range(len(passage_chunks)), budget=BUDGET))
    return pages, passages


def summarize(rows: list[dict]) -> dict:
    visible = [row for row in rows if row["reference_visible"]]
    return {
        "n": len(rows), "answer_f1": mean(row["answer_f1"] for row in rows),
        "exact_count": sum(int(row["exact_match"]) for row in rows),
        "reference_visible_count": len(visible),
        "exact_when_reference_visible": sum(int(row["exact_match"]) for row in visible),
        "tokens_mean": mean(row["context_tokens"] for row in rows),
        "page_recall": mean(row["page_recall"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--predictions", type=Path, default=Path("results/per_question.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/answer_diagnostics.json"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/ragbench"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    torch.manual_seed(SEED)
    prepared = args.data / "prepared"
    papers = read_json(prepared / "documents.json")
    questions = read_json(prepared / "questions.json")
    predictions = previous_answers(args.predictions, questions)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    run_cache = args.cache / cache_key(prepared, device)
    context_file = run_cache / f"{STRATEGY}.retrieval.json"
    saved_contexts = read_json(context_file)["strict"] if context_file.exists() else None
    full_index, known_articles = search_contexts(papers, questions, device, saved_contexts)
    baseline = predictions["full_index_strict"]
    for question, item, row in zip(questions, full_index, baseline, strict=True):
        recalculated = evaluate(question, item, row["answer"])
        if any(recalculated[name] != row[name] for name in ("page_recall", "reference_visible", "context_tokens")):
            raise ValueError(f"Strict retrieval differs from the main run for {question['id']}")
    oracle_pages, oracle_paragraphs = oracle_contexts(papers, questions, args.data)
    contexts = {
        "extractive_prompt_strict": full_index,
        "known_article_strict": known_articles,
        "oracle_pages_strict": oracle_pages,
        "oracle_paragraphs_strict": oracle_paragraphs,
    }
    answerer = None
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    queries = [query_text(question) for question in questions]
    extractive_queries = [f"{query}\n{EXTRACTIVE_INSTRUCTION}" for query in queries]
    for name, items in contexts.items():
        checkpoint = run_cache / "diagnostics" / revision / f"{name}.json"
        if checkpoint.exists():
            answers = read_json(checkpoint)
        else:
            if answerer is None:
                answerer = Answerer(device)
            current_queries = extractive_queries if name == "extractive_prompt_strict" else queries
            answers = answerer.generate(current_queries, [item["context"] for item in items])
            write_json(checkpoint, answers)
        predictions[name] = [
            {"question_id": question["id"], **evaluate(question, item, answer)}
            for question, item, answer in zip(questions, items, answers, strict=True)
        ]
        print(f"  {name}: {len(answers)} answers", flush=True)

    summaries = {name: summarize(rows) for name, rows in predictions.items()}
    summaries["oracle_paragraphs_strict"].pop("page_recall")
    plan = bootstrap_plan(questions, SEED)
    for name in contexts:
        differences = np.array([
            current["answer_f1"] - previous["answer_f1"]
            for current, previous in zip(predictions[name], baseline, strict=True)
        ])
        summaries[name]["f1_delta_vs_full_index_strict"] = float(np.mean(differences))
        summaries[name]["f1_delta_ci95"] = paired_interval(differences, plan)
    write_json(args.out, {
        "strategy": STRATEGY, "budget": BUDGET, "environment": environment(device),
        "extractive_instruction": EXTRACTIVE_INSTRUCTION,
        "contrast_baseline": "full_index_strict",
        "comparisons": summaries,
        "additional_predictions": {
            name: [
                {key: value for key, value in row.items() if name != "oracle_paragraphs_strict" or not key.startswith("page_")}
                for row in predictions[name]
            ]
            for name in contexts
        },
    })
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
