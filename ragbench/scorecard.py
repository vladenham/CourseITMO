import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import answer_judge
from .data import SEED, lexical_tokens
from .experiment import BUDGET, query_text
from .extension_data import DOMAINS
from .extension_page_variants import PAGE_METHODS, PAGE_TOKENS, evaluation_pages
from .io import read_json, write_json
from .metrics import bootstrap_plan, paired_interval, search_scores

RESULTS = Path("results")
CACHE = Path(".cache")
FROZEN_RECURSIVE = "recursive_balanced_512_50"
REFUSALS = {"unanswerable", "unknown", "insufficient information", "not enough information"}
REFUSAL_OPENING = re.compile(
    r"^[\s*_`]*(?:unanswerable|unknown|insufficient information|not enough information)[*_`]*(?=\s*(?:$|[.!?:\n]))",
    re.IGNORECASE,
)
POLAR_ANSWERS = {"yes", "no"}
DETAIL_QUESTIONS = {"what", "which", "who", "whose", "when", "where", "why", "how", "list", "name", "give", "find", "describe", "explain"}
METRICS = ("document_f1", "page_f1", "accuracy", "groundedness")


@dataclass(slots=True)
class Example:
    id: str
    doc: str
    group: str
    query: str
    references: list[str]
    answer: str
    context: str
    doc_f1: float | None
    page_f1: float | None
    jointly_required: bool = False
    page_details: tuple[float, float, int] | None = None


def adaptive_k(chunk_stats):
    size = chunk_stats.get("mean_chunk_tokens")
    if size is None:
        size = chunk_stats["total_index_tokens"] / chunk_stats["chunks"]
    return max(1, round(BUDGET / size))


def file(path):
    return read_json(RESULTS / path)


def pick(paths, accepts):
    matches = []
    for path in sorted(set(paths)):
        value = read_json(path)
        if accepts(value):
            matches.append((path, value))
    if not matches or any(value != matches[0][1] for _, value in matches[1:]):
        raise ValueError(f"Expected a matching saved run, found {[str(p) for p, _ in matches]}")
    return matches[0]


def qasper():
    full = file("full_test.json")
    rows = {r["question_id"]: r for r in full["predictions"]}
    prepared = Path("data/prepared/documents.json")
    if sha256(prepared.read_bytes()).hexdigest() != full["documents_sha256"]:
        raise ValueError("The prepared documents do not match the saved full test")
    titles = {r["id"]: r["title"] for r in read_json(prepared)}
    index = file("summary.json")["index"]
    methods = {name: ({qid: row[name] for qid, row in rows.items()}, index[name]["adaptive_k"])
               for name in full["all"]["answer_f1"]}
    revised = file("recursive_ablation.json")["test"]
    methods["recursive_512"] = (revised["predictions"], adaptive_k(revised["index"]))
    variants = file("page_chunking.json")
    methods.update({name: ({qid: pred[name] for qid, pred in variants["predictions"].items()}, adaptive_k(result["index"]))
                    for name, result in variants["test"].items()})

    located, = (CACHE / "qasper-agentic").glob("*/agentic.contexts.json")
    agentic_answers = {}
    for part in sorted(located.parent.glob("agentic.answers.*.json")):
        agentic_answers.update(read_json(part))
    if agentic_answers.keys() != rows.keys():
        raise ValueError("Missing answers from Agentic Routing")
    q_rows = {}
    roots = ("full-test/*", "topic-based/full/*", "recursive-ablation/*/test", "chunking-page-benchmark/*/test")
    methods["agentic"] = ({}, file("qasper_agentic.json")["index"]["adaptive_k"])
    for name, (predictions, k) in methods.items():
        archived_name = FROZEN_RECURSIVE if name == "recursive_512" else name
        if name == "agentic":
            contexts = read_json(located)
        else:
            _, contexts = pick((p for root in roots for p in CACHE.glob(f"{root}/{archived_name}.contexts.json")),
                lambda saved: saved.keys() == rows.keys() and all(
                    c["tokens"] == predictions[qid]["context_tokens"] and
                    sorted(page for doc, page in c["pages"] if doc == rows[qid]["doc_id"]) ==
                    predictions[qid]["pages_from_source_paper"] for qid, c in saved.items()))
        if contexts.keys() != rows.keys() or any(not 0 < c["tokens"] <= BUDGET for c in contexts.values()):
            raise ValueError(f"Unexpected full-test contexts for {name}")
        examples = []
        for qid, row in rows.items():
            doc = row["doc_id"]
            context = contexts[qid]
            pages = {tuple(p) for p in context["pages"]}
            reference = {(doc, page) for page in row["gold_pages"]}
            query = query_text({"title": titles[doc], "question": row["question"]})
            answer = agentic_answers[qid] if name == "agentic" else predictions[qid]["answer"]
            examples.append(Example(qid, doc, doc, query, row["references"], answer, context["text"],
                search_scores({p[0] for p in pages}, {doc})[2], search_scores(pages, reference)[2] if reference else None))
        q_rows[name] = (k, examples)
    return q_rows


def qasper_short():
    queries = read_json(Path("data/prepared/questions.json"))
    updated = file("recursive_comparisons.json")["qasper_short"]
    index = file("summary.json")["index"]
    frozen = file("page_chunking_short.json")["strategies"]
    per_method = defaultdict(dict)
    with (RESULTS / "per_question.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["mode"] == "adaptive":
                per_method[row["strategy"]][row["question_id"]] = row
    per_method["recursive_512"] = {q["question_id"]: q for q in updated["modes"]["adaptive"]["predictions"]}
    per_method.update({name: {q["question_id"]: q for q in run["modes"]["adaptive"]["predictions"]}
                       for name, run in frozen.items()})
    index = {**index, "recursive_512": updated["index"], **{name: run["index"] for name, run in frozen.items()}}
    sources = ("ragbench/*", "topic-based/short/cache", "chunking-page-benchmark/short/*")
    out = {}
    for method, rows in per_method.items():
        if set(rows) != {q["id"] for q in queries}:
            raise ValueError(f"Incorrect short-answer selection in {method}")
        paths = (list(CACHE.glob("recursive-comparisons/*/short/short_contexts.json")) if method == "recursive_512"
                 else [path for folder in sources for path in CACHE.glob(f"{folder}/{method}.retrieval.json")])
        matches = []
        for path in sorted(paths):
            values = read_json(path)
            contexts = values.get("contexts", values)["adaptive"]
            if len(contexts) == len(queries) and all(c["tokens"] == int(rows[q["id"]]["context_tokens"])
                                                   for q, c in zip(queries, contexts, strict=True)):
                matches.append(contexts)
        if not matches or any(c != matches[0] for c in matches[1:]):
            raise ValueError(f"Cannot identify the short-answer contexts for {method}")
        examples = []
        for q, c in zip(queries, matches[0], strict=True):
            row = rows[q["id"]]
            pages = {(hit["doc"], p) for hit in c["hits"] for p in hit["pages"]}
            archived = row["retrieved_pages"]
            if pages != {tuple(p) for p in (json.loads(archived) if isinstance(archived, str) else archived)}:
                raise ValueError(f"Different short-answer context retrieval for {q['id']}")
            examples.append(Example(q["id"], q["doc_id"], q["doc_id"], query_text(q), q["answers"],
                                    row["answer"], c["context"], float(row["document_f1"]), float(row["page_f1"])))
        out[method] = (index[method]["adaptive_k"], examples)
    return out


def pages_of(spans, page_map):
    pages = set()
    for doc, left, right in spans:
        intervals = page_map[doc]
        if not intervals or not 0 <= left < right <= intervals[-1][1]:
            raise ValueError(f"Invalid span {doc!r}: {left}, {right}")
        pages.update((doc, i) for i, (start, end) in enumerate(intervals, 1) if start < right and left < end)
    return pages


def extension():
    selection = file("extension/compact_selection.json")
    corpus = read_json(Path("data/extension/labeled/documents.json"))
    questions = {q["id"]: q for q in read_json(Path("data/extension/labeled/questions.json"))}
    domains = {d: set(selection[d]["questions"]) for d in DOMAINS}
    allowed = {d: set(selection[d]["documents"]) for d in DOMAINS}
    domains["mixed"] = set.union(*domains.values())
    allowed["mixed"] = set.union(*allowed.values())
    page_map = {doc: evaluation_pages(corpus[doc]["text"]) for doc in allowed["mixed"]}
    del corpus
    original = file("extension/compact_metrics.json")
    page_variants = file("extension/page_variants.json")
    if page_variants["page_tokens"] != PAGE_TOKENS or page_variants["budget"] != BUDGET:
        raise ValueError("The page-variant run used a different virtual page or context size")
    routed = file("extension/agentic.json")["summary"]
    recursive = file("recursive_comparisons.json")["extension"]
    root = CACHE / "recursive-comparisons"
    old = defaultdict(dict)
    for folder, scope_key in (("extension/one-hour", "domain"), ("topic-based/extension", "domain"),
                              ("extension/agentic", "scope"), ("extension/page-variants", "domain")):
        for row in read_json(CACHE / folder / "per_question.json"):
            scope, method = row[scope_key], row["method"]
            if scope in domains and method not in {"oracle", "recursive_512"}:
                old[scope, method][row["id"]] = row
    for scope in domains:
        rows = {row["question_id"]: row for row in recursive[scope]["predictions"]}
        _, archived = pick(root.glob(f"*/extension/{scope}/{FROZEN_RECURSIVE}.retrieval.json"), lambda saved:
            set(saved["contexts"]) == domains[scope] and all(c["tokens"] == rows[qid]["context_tokens"]
                                                           for qid, c in saved["contexts"].items()))
        old[scope, "recursive_512"] = {qid: {**rows[qid], "context": context} for qid, context in archived["contexts"].items()}

    mixed_names = {"fixed_512", "recursive_512", "semantic_window_0", "topic_based", "heading_rule", "agentic"}
    result = defaultdict(dict)
    for (scope, method), rows in old.items():
        if scope == "mixed" and method not in mixed_names:
            continue
        if rows.keys() != domains[scope]:
            raise ValueError(f"Incomplete four-domain coverage for {scope}/{method}")
        if method in PAGE_METHODS:
            stats = page_variants["indices"][scope][method]
        elif method == "recursive_512":
            stats = recursive[scope]
        else:
            stats = routed[scope][method] if method in {"heading_rule", "agentic"} else original[scope][method]
        result[scope][method] = (stats, [])
        for qid, row in rows.items():
            q, context = questions[qid], row["context"]
            hits = [(h["doc"], h["left"], h["right"]) for h in context["hits"]]
            if any(doc not in allowed[scope] for doc, _, _ in hits) or not 0 < context["tokens"] <= BUDGET:
                raise ValueError(f"Invalid archived context for {qid}")
            reference = pages_of((span for alternative in q["evidence"] for span in alternative), page_map)
            returned = pages_of(hits, page_map)
            precision, recall, page_f1 = search_scores(returned, reference)
            refs = ["Unanswerable"] if q["unanswerable"] else q["answers"]
            result[scope][method][1].append(Example(qid, q["doc_id"], q["group"], q["query"], refs,
                row["answer"], context["text"], row["document_f1"], page_f1 if reference else None,
                jointly_required=q["domain"] == "contracts",
                page_details=(precision, recall, len(returned)) if reference else None))
    if any(not set(PAGE_METHODS) <= result[domain].keys() for domain in DOMAINS):
        raise ValueError("The four-domain test lacks a page-aware strategy")
    return result


def normalized(text):
    return " ".join(text.casefold().split())


def judgments(example, jobs):
    def enqueue(metric, fields):
        item = answer_judge.signature(metric, fields)
        jobs[item] = (metric, fields)
        return item

    candidate = example.answer
    compact = " ".join(lexical_tokens(candidate))
    refs = list(dict.fromkeys(example.references))
    reference_words = {" ".join(lexical_tokens(reference)) for reference in refs}
    allows_refusal = bool(reference_words & REFUSALS)
    has_answer = bool(reference_words - REFUSALS - {""})
    abstained = compact in REFUSALS or bool(REFUSAL_OPENING.match(candidate))
    last_line = example.query.rstrip().splitlines()[-1].removeprefix("Question:") if example.query.strip() else ""
    query_words = lexical_tokens(last_line)
    missing_detail = compact in POLAR_ANSWERS and bool(query_words and query_words[0] in DETAIL_QUESTIONS)
    if not compact:
        accurate = False
    elif abstained:
        accurate = allows_refusal
    elif not has_answer:
        accurate = False
    elif compact in POLAR_ANSWERS and (reference_words & POLAR_ANSWERS or missing_detail):
        accurate = compact in reference_words
    elif (not example.jointly_required or len(refs) == 1) and normalized(candidate) in {normalized(r) for r in refs}:
        accurate = True
    else:
        rule = ("The references are relevant annotated clauses. Include the information from each distinct "
                "clause required by the question." if example.jointly_required else
                "The references are alternative accepted answers. Agreement with any one is sufficient.")
        accurate = enqueue("accuracy", {"question": example.query, "candidate": candidate,
                                        "reference_rule": rule, "references": refs})
    grounded = (False if not compact or abstained or missing_detail else enqueue("groundedness", {
        "question": example.query, "candidate": candidate, "excerpts": example.context,
    })) if has_answer else None
    return accurate, grounded


def report_metrics(cases):
    values = {key: [case[key] for case in cases if case[key] is not None] for key in METRICS}
    return {"questions": len(cases), **{key: mean(v) for key, v in values.items()},
            "n": {key: len(v) for key, v in values.items()}}


def intervals(tables, cases):
    for scope, methods in cases.items():
        control = {r["question_id"]: r for r in methods["fixed_512"]}
        for name, rows in methods.items():
            if name == "fixed_512":
                continue
            relevant = [{"doc_id": r["group"], "delta": float(r["accuracy"]) - float(control[r["question_id"]]["accuracy"])}
                        for r in rows]
            plan = bootstrap_plan(relevant, SEED)
            diffs = np.array([r["delta"] for r in relevant])
            tables[scope][name]["accuracy_vs_fixed_512"] = {"delta": float(diffs.mean()), "ci_95": paired_interval(diffs, plan)}


def load_runs(scope):
    sets = {}
    indices = {}
    if scope != "short":
        sets["qasper"] = qasper()
        ext = extension()
        for domain, methods in ext.items():
            sets[domain] = {method: (adaptive_k(stats), rows) for method, (stats, rows) in methods.items()}
        indices = {method: [ext[d][method][0] for d in DOMAINS] for method in ext[DOMAINS[0]]}
    if scope != "main":
        sets["short"] = qasper_short()
    return sets, indices


def prepare_judgments(sets):
    jobs = {}
    pending = {}
    for scope, methods in sets.items():
        pending[scope] = {}
        for name, (_, examples) in methods.items():
            pending[scope][name] = [{"question_id": ex.id, "group": ex.group,
                **dict(zip(METRICS, (ex.doc_f1, ex.page_f1, *judgments(ex, jobs)), strict=True))} for ex in examples]
    return pending, jobs


def aggregate(pending, sets, indices, verdicts):
    page_keys = ("precision", "recall", "retrieved_pages")
    tables = {}
    for scope, methods in pending.items():
        tables[scope] = {}
        for name, rows in methods.items():
            for entry in rows:
                for field in ("accuracy", "groundedness"):
                    if isinstance(entry[field], str):
                        entry[field] = verdicts[entry[field]] >= 0.5
            k, examples = sets[scope][name]
            table = tables[scope][name] = {"k": k, **report_metrics(rows)}
            details = [ex.page_details for ex in examples if ex.page_details is not None]
            if details:
                table["page_details"] = dict(zip(page_keys, map(mean, zip(*details)), strict=True))
    if indices:
        tables["extension"] = {}
        for method, stats in indices.items():
            values = [tables[d][method] for d in DOMAINS]
            totals = {key: sum(s[key] for s in stats) for key in ("chunks", "total_index_tokens")}
            tables["extension"][method] = {"k": adaptive_k(totals), "questions": sum(v["questions"] for v in values),
                **{key: mean(v[key] for v in values) for key in METRICS},
                "n": {key: sum(v["n"][key] for v in values) for key in METRICS},
                "page_details": {key: mean(v["page_details"][key] for v in values) for key in page_keys}}
        pending["extension"] = {method: [r for d in DOMAINS for r in pending[d][method]] for method in indices}
    intervals(tables, pending)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("all", "main", "short"), default="all")
    args = parser.parse_args()
    sets, indices = load_runs(args.scope)
    pending, jobs = prepare_judgments(sets)
    print(f"Loaded {sum(len(rows) for methods in pending.values() for rows in methods.values())} archived answers", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.74)
    verdicts = answer_judge.run_jobs(jobs, CACHE / "scorecard-judge", device)
    tables = aggregate(pending, sets, indices, verdicts)
    out = RESULTS / "scorecard.json"
    if args.scope != "all" and out.exists():
        previous = read_json(out)
        tables = {**previous["tables"], **tables}
        pending = {**previous["predictions"], **pending}
    write_json(out, {"judge": answer_judge.MODEL, "judge_revision": answer_judge.REVISION, "judge_device": device,
        "evaluation_page_tokens_in_extension": PAGE_TOKENS, "judge_cutoff": 0.5,
        "judge_system": answer_judge.SYSTEM, "judge_rubrics": answer_judge.RUBRICS,
        "tables": tables, "predictions": pending}, compact=True)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
