import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import chunking, fast_propositions, models, retrieval, t5_cuda, topic_chunking
from .chunking import STRATEGIES, Chunk, SourceDocument, adaptive_k, token_count
from .data import SEED
from .io import read_json, write_json
from .metrics import BASELINE, CONTRASTS, METRICS, bootstrap_plan, decision, evaluate, paired_interval
from .models import Answerer, Embedder, environment, release_cuda
from .retrieval import build_context

BUDGET = 2000
MODES = ("adaptive", "strict")
PROPOSITION_BLOCK_SIZE = 24


def query_text(query: dict) -> str:
    return f'Paper: {query["title"].strip()}\nQuestion: {query["question"]}'


def cache_key(data: Path, device: str) -> str:
    sha = hashlib.sha256()
    for path in (
        data / "documents.json", data / "questions.json", Path(chunking.__file__), Path(models.__file__),
        Path(retrieval.__file__), Path(t5_cuda.__file__), Path(fast_propositions.__file__), Path(__file__),
        Path(topic_chunking.__file__),
    ):
        sha.update(path.read_bytes())
    sha.update(json.dumps(environment(device), sort_keys=True).encode("utf-8"))
    return sha.hexdigest()[:20]


def save_chunks(path: Path, chunks: list[Chunk], extra: dict) -> None:
    write_json(path, {"chunks": [asdict(chunk) for chunk in chunks], **extra}, compact=True)


def load_chunks(path: Path) -> tuple[list[Chunk], dict]:
    data = read_json(path)
    return [Chunk(**chunk) for chunk in data.pop("chunks")], data


def proposition_block(docs: list[SourceDocument], cache: Path, device: str) -> tuple[list[Chunk], dict]:
    sha = hashlib.sha256()
    for path in (Path(chunking.__file__), Path(models.__file__), Path(t5_cuda.__file__), Path(fast_propositions.__file__)):
        sha.update(path.read_bytes())
    sha.update(json.dumps(environment(device), sort_keys=True).encode("utf-8"))
    for doc in docs:
        sha.update(json.dumps(asdict(doc), ensure_ascii=False).encode("utf-8"))
    checkpoint = cache / "proposition-shards" / sha.hexdigest()[:20]
    path = checkpoint / "chunks.json"
    if path.exists():
        return load_chunks(path)
    chunks, stats = models.propositions(
        chunking.proposition_inputs(docs), device, checkpoint / "batches", cache / "converted-models",
    )
    save_chunks(path, chunks, stats)
    release_cuda()
    return chunks, stats


def get_chunks(strategy: str, docs: list[SourceDocument], cache: Path, device: str, embedder=None) -> tuple[list[Chunk], dict]:
    path = cache / f"{strategy}.chunks.json"
    if path.exists():
        return load_chunks(path)
    started = perf_counter()
    extra = {}
    if strategy == "proposition":
        chunks = []
        extra = {"input_passages": 0, "sentence_fallbacks": 0, "oversized_inputs": 0}
        for offset in range(0, len(docs), PROPOSITION_BLOCK_SIZE):
            block, counts = proposition_block(docs[offset:offset + PROPOSITION_BLOCK_SIZE], cache.parent, device)
            chunks.extend(block)
            for name in extra:
                extra[name] += counts[name]
    elif strategy == "semantic":
        chunks = chunking.semantic_chunks(docs, embedder)
        extra["sentence_embedding_truncations"] = embedder.truncated
    elif strategy == topic_chunking.TOPIC_BASED:
        chunks = []
        for doc in docs:
            sentences = chunking.sentence_spans(doc.text, 0, len(doc.text))
            for spans in topic_chunking.topic_spans(doc.text, sentences):
                texts, parts, start = [], [], 0
                for left, right in spans:
                    fragment = doc.chunk(left, right)
                    source = doc.text[left:right]
                    texts.append(source)
                    offset = start + len(source) - len(source.lstrip())
                    parts.extend((page, offset + a, offset + b) for page, a, b in fragment.parts)
                    start += len(source) + len(topic_chunking.SEPARATOR)
                chunks.append(Chunk(doc.id, topic_chunking.SEPARATOR.join(texts), tuple(parts)))
    else:
        chunks = chunking.verbatim_chunks(strategy, docs)
    if not chunks or {chunk.doc_id for chunk in chunks} != {doc.id for doc in docs}:
        raise RuntimeError(f"Incomplete coverage for {strategy}")
    extra["chunking_seconds"] = perf_counter() - started
    save_chunks(path, chunks, extra)
    return chunks, extra


def run_retrieval(docs: list[SourceDocument], queries: list[str], cache: Path, device: str,
                  strategies: tuple[str, ...] = STRATEGIES) -> dict:
    results = {}
    for strategy in strategies:
        path = cache / f"{strategy}.retrieval.json"
        if path.exists():
            results[strategy] = read_json(path)
    if len(results) == len(strategies):
        return results

    embedder = Embedder(device)
    query_vectors = embedder(queries)
    for strategy in strategies:
        if strategy in results:
            continue
        if strategy == "proposition" and not (cache / "proposition.chunks.json").exists():
            del embedder
            release_cuda()
            get_chunks(strategy, docs, cache, device)
            release_cuda()
            embedder = Embedder(device)
        chunks, stats = get_chunks(strategy, docs, cache, device, embedder)
        lengths = [token_count(chunk.text) for chunk in chunks]
        k = adaptive_k(lengths, BUDGET)
        stats.update(
            chunk_count=len(chunks), mean_chunk_tokens=float(np.mean(lengths)),
            median_chunk_tokens=float(np.median(lengths)), p90_chunk_tokens=float(np.quantile(lengths, 0.9)),
            max_chunk_tokens=max(lengths), adaptive_k=k,
        )
        started = perf_counter()
        vectors = embedder([chunk.text for chunk in chunks])
        stats.update(embedding_seconds=perf_counter() - started, embedding_truncations=embedder.truncated)
        ranking = np.argsort(-(query_vectors @ vectors.T), axis=1, kind="stable")
        contexts = {
            "adaptive": [build_context(chunks, ranked, k=k) for ranked in ranking],
            "strict": [build_context(chunks, ranked, budget=BUDGET) for ranked in ranking],
        }
        results[strategy] = {"index": stats, **contexts}
        write_json(cache / f"{strategy}.retrieval.json", results[strategy], compact=True)
        print(f"  {strategy}: {len(chunks)} chunks, k={k}", flush=True)
    del embedder
    release_cuda()
    return results


def run_generation(queries: list[str], retrieval: dict, cache: Path, device: str,
                   strategies: tuple[str, ...] = (*STRATEGIES, "no_context")) -> dict:
    outputs = {}
    answerer = None
    for strategy in strategies:
        modes = MODES if strategy != "no_context" else ("control",)
        for mode in modes:
            path = cache / f"{strategy}.{mode}.answers.json"
            if path.exists():
                outputs[strategy, mode] = read_json(path)
                continue
            if answerer is None:
                answerer = Answerer(device)
            contexts = (
                [item["context"] for item in retrieval[strategy][mode]] if strategy != "no_context"
                else [None] * len(queries)
            )
            answers = answerer.generate(queries, contexts)
            outputs[strategy, mode] = answers
            write_json(path, answers)
            print(f"  {strategy} / {mode}: {len(answers)} answers", flush=True)
    del answerer
    release_cuda()
    return outputs


def csv_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value for key, value in row.items()})


def analyse(queries: list[dict], retrieval: dict, outputs: dict, target: Path, device: str, audit: dict) -> None:
    rows = {}
    summary = []
    for (strategy, mode), predictions in outputs.items():
        contexts = (
            retrieval[strategy][mode] if strategy != "no_context"
            else [{"hits": [], "blocks": [], "tokens": 0} for _ in queries]
        )
        scores = [evaluate(query, context, answer) for query, context, answer in zip(queries, contexts, predictions, strict=True)]
        rows[strategy, mode] = scores
        context_lengths = [score["context_tokens"] for score in scores]
        summary.append({
            "strategy": strategy, "mode": mode, "n": len(scores),
            **{metric: float(np.mean([score[metric] for score in scores])) for metric in METRICS},
            "tokens_mean": float(np.mean(context_lengths)), "tokens_min": min(context_lengths), "tokens_max": max(context_lengths),
            "retrieved_chunks_mean": float(np.mean([score["retrieved_chunks"] for score in scores])),
            "abstention_rate": float(np.mean([score["abstained"] for score in scores])),
        })
    plan = bootstrap_plan(queries, SEED)
    contrasts = []
    for mode in MODES:
        for hypothesis, strategy, metric, direction in CONTRASTS:
            differences = np.array([
                current[metric] - baseline[metric]
                for current, baseline in zip(rows[strategy, mode], rows[BASELINE, mode], strict=True)
            ])
            interval = paired_interval(differences, plan)
            contrasts.append({
                "hypothesis": hypothesis, "strategy": strategy, "mode": mode, "metric": metric,
                "delta": float(np.mean(differences)), "ci_low": interval[0], "ci_high": interval[1],
                "direction": direction, "verdict": decision(interval, direction),
            })

    target.mkdir(parents=True, exist_ok=True)
    index = {}
    for strategy in STRATEGIES:
        statistics = dict(retrieval[strategy]["index"])
        statistics["chunking_seconds_last_invocation"] = statistics.pop("chunking_seconds")
        index[strategy] = statistics
    write_json(target / "summary.json", {
        "environment": {**environment(device), "python": platform.python_version()},
        "seed": SEED, "budget": BUDGET, "source_archive_sha256": audit["archive_sha256"],
        "corpus": {
            "source_test_documents": audit["source_test_documents"], "source_test_questions": audit["source_test_questions"],
            "documents": len(audit["papers"]), "pages": sum(row["pdf_pages"] for row in audit["papers"]),
            "text_pages": sum(row["text_pages"] for row in audit["papers"]),
            "tokens": sum(row["document_tokens"] for row in audit["papers"]),
            "excluded_documents": len(audit["skipped_documents_during_selection"]),
            "questions": len(queries), "question_documents": len({query["doc_id"] for query in queries}),
            "multi_page_questions": sum(len(query["pages"]) > 1 for query in queries),
            "question_filter": audit["question_filter"],
        },
        "index": index, "scores": summary, "contrasts": contrasts,
    })
    csv_rows(target / "metrics.csv", summary)
    csv_rows(target / "hypotheses.csv", contrasts)
    csv_rows(target / "per_question.csv", [
        {
            "strategy": strategy, "mode": mode, "question_id": query["id"], "doc_id": query["doc_id"],
            "question": query["question"], "gold_pages": query["pages"], "references": query["answers"],
            **score,
        }
        for (strategy, mode), scores in rows.items() for query, score in zip(queries, scores, strict=True)
    ])
    print(f"Evaluated {len(queries)} questions in {len(rows)} settings. Results: {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare chunkers with a shared RAG pipeline")
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/ragbench"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    cuda_available = torch.cuda.is_available()
    device = ("cuda" if cuda_available else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not cuda_available:
        parser.error("CUDA is unavailable in this PyTorch installation")
    torch.manual_seed(SEED)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    docs = [SourceDocument.from_record(record) for record in read_json(args.data / "documents.json")]
    queries = read_json(args.data / "questions.json")
    audit = read_json(args.data / "audit.json")
    if not docs or not queries:
        parser.error("Prepare the documents and questions with python -m ragbench.data first")
    cache = args.cache / cache_key(args.data, device)
    query_strings = [query_text(query) for query in queries]
    retrieval = run_retrieval(docs, query_strings, cache, device)
    outputs = run_generation(query_strings, retrieval, cache, device)
    analyse(queries, retrieval, outputs, args.out, device, audit)


if __name__ == "__main__":
    main()
