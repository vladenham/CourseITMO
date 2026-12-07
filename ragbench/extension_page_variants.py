import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from .chunking import SourceDocument, fixed_windows
from .data import SEED
from .experiment import PROPOSITION_BLOCK_SIZE, proposition_block
from .extension import BUDGET, Bench, automatic_scores, generate
from .extension_chunking import Method, Piece
from .extension_data import DOMAINS
from .io import read_json, write_json
from .models import Answerer, Embedder, environment, release_cuda
from .page_chunking import group_propositions, semantic_profiles, semantic_windows

PAGE_TOKENS = 1500
PAGE_METHODS = ("page", "semantic_bounded_1024_pages", "proposition", "proposition_grouped_768_pages")


def evaluation_pages(text):
    return list(fixed_windows(text, 0, len(text), PAGE_TOKENS, 0))


def page_document(record):
    text = record["text"]
    pages = tuple((i, left, right) for i, (left, right) in enumerate(evaluation_pages(text), 1)
                  if text[left:right].strip())
    return SourceDocument(record["id"], record["title"], text, pages)


def verbatim_piece(doc, left, right):
    value = doc.text[left:right]
    return Piece(doc.id, left + len(value) - len(value.lstrip()), left + len(value.rstrip()))


def proposition_pieces(chunks, page_coordinates):
    pieces = []
    for chunk in chunks:
        [page] = {page for page, _, _ in chunk.parts}
        left, right = page_coordinates[chunk.doc_id][page]
        pieces.append(Piece(chunk.doc_id, left, right, generated=chunk.text))
    return pieces


class ReusedPageBench(Bench):
    def __init__(self, documents, questions, output, device, model, artifacts):
        super().__init__(documents, questions, output, device, model)
        self.artifacts = artifacts

    def pieces(self, method):
        return self.artifacts[method.name], {}


def prepare_index(corpus, selected, device, model_cache, stage, scope):
    output = stage / scope / "chunks.json"
    if output.exists():
        return {name: [Piece(**piece) for piece in pieces] for name, pieces in read_json(output).items()}
    start = perf_counter()
    original = []
    for offset in range(0, len(corpus), PROPOSITION_BLOCK_SIZE):
        group, _ = proposition_block(corpus[offset:offset + PROPOSITION_BLOCK_SIZE], model_cache, device)
        original.extend(group)
    coordinates = {d.id: {page: (a, b) for page, a, b in d.pages} for d in corpus}
    by_page = {"page": [verbatim_piece(d, left, right) for d in corpus for _, left, right in d.pages]}
    config = selected["proposition_grouped_768_pages"]
    grouped = group_propositions(original, config["maximum"], config["within_page"])
    by_page["proposition"] = proposition_pieces(original, coordinates)
    by_page["proposition_grouped_768_pages"] = proposition_pieces(grouped, coordinates)
    del original, grouped
    embed = Embedder(device)
    profiles = semantic_profiles(corpus, embed)
    del embed
    release_cuda()
    config = selected["semantic_bounded_1024_pages"]
    bounded = []
    for doc in corpus:
        units, pages, scores = profiles[doc.id]
        for first, stop in pages:
            bounded.extend(verbatim_piece(doc, left, right) for left, right in
                           semantic_windows(doc.text, units, scores, first, stop, config["maximum"]))
    by_page["semantic_bounded_1024_pages"] = bounded
    if any({c.doc for c in pieces} != {doc.id for doc in corpus} for pieces in by_page.values()):
        raise ValueError(f"Incomplete page-variant index in {scope}")
    from dataclasses import asdict

    write_json(output, {name: [asdict(piece) for piece in pieces] for name, pieces in by_page.items()}, compact=True)
    print(f"{scope}: built {sum(map(len, by_page.values()))} pieces in {perf_counter() - start:.1f}s", flush=True)
    return by_page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/extension/page-variants"))
    parser.add_argument("--model-cache", type=Path, default=Path(".cache/ragbench"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.74)
    selection = read_json(Path("results/extension/compact_selection.json"))
    dataset = Path("data/extension/labeled")
    selected = read_json(Path("results/page_chunking.json"))["dev"]["selected"]
    if set(selected) != set(PAGE_METHODS) - {"page", "proposition"} or not all(v["within_page"] for v in selected.values()):
        raise ValueError("The archived QASPER variants differ from the expected page-aware methods")
    documents = read_json(dataset / "documents.json")
    questions = {q["id"]: q for q in read_json(dataset / "questions.json")}
    subgroups = {domain: ([documents[key] for key in selection[domain]["documents"]],
                          [questions[key] for key in selection[domain]["questions"]]) for domain in DOMAINS}
    del documents, questions
    settings = {"environment": environment(device), "page_tokens": PAGE_TOKENS, "selected": selected}
    signature = hashlib.sha256(json.dumps([subgroups, settings], ensure_ascii=False).encode())
    for name in (Path(__file__), Path("ragbench/extension.py"), Path("ragbench/extension_chunking.py"),
                 Path("ragbench/page_chunking.py")):
        signature.update(name.read_bytes())
    stage = args.cache / signature.hexdigest()[:20]

    # Release the proposition model before loading the sentence and chunk embedder.
    retrieved = {}
    for domain, (docs, queries) in subgroups.items():
        path = stage / domain
        baseline = read_json(Path(".cache/extension/one-hour/test") / domain / "fixed_512.retrieval.json")
        corpus = [page_document(doc) for doc in docs]
        chunks = prepare_index(corpus, selected, device, args.model_cache, stage, domain)
        embed = Embedder(device)
        bench = ReusedPageBench(docs, queries, path, device, embed, chunks)
        if bench.signature != baseline["settings"]["signature"]:
            raise ValueError(f"Different four-domain corpus or questions for {domain}")
        retrieved[domain] = {name: bench.retrieve(Method(name, "prepared")) for name in PAGE_METHODS}
        del bench, embed, chunks
        release_cuda()

    baseline = read_json(Path(".cache/extension/one-hour/per_question.json"))
    shared = {(row["query"], row["context"]["text"]): row["answer"] for row in baseline}
    del baseline
    model = Answerer(device)
    rows = []
    indices = {}
    for domain, (_, queries) in subgroups.items():
        indices[domain] = {}
        for name, run in retrieved[domain].items():
            contexts = run["contexts"]
            answers = generate(queries, contexts, model, stage / domain, name, shared)
            indices[domain][name] = run["index"]
            for q in queries:
                context, answer = contexts[q["id"]], answers[q["id"]]
                if not 0 < context["tokens"] <= BUDGET:
                    raise ValueError(f"Outside the shared token budget for {q['id']}")
                rows.append({"domain": domain, "method": name, "id": q["id"], "answer": answer,
                             "context": context, **automatic_scores(q, context, answer)})
            print(f"{domain} / {name}: {len(answers)} answers", flush=True)
    write_json(args.cache / "per_question.json", rows, compact=True)
    write_json(Path("results/extension/page_variants.json"), {**settings, "run": stage.name,
                                                            "indices": indices, "budget": BUDGET}, compact=True)


if __name__ == "__main__":
    main()
