import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from . import topic_chunking
from .chunking import PropositionInput, natural_units, pack_units, sentence_spans
from .data import lexical_tokens
from .extension_chunking import (BASE, ORIGINAL, RECURSIVE, STANDARD, TOPIC, Method, Piece, blocks,
                                build_pieces, pack_context, piece_text, semantic_scores, sentences,
                                size_summary, uncovered)
from .extension_data import DOMAINS, digest
from .io import read_json, write_json
from .metrics import search_scores, word_f1
from .models import Answerer, Embedder, environment, propositions

BUDGET = 2000
MAX_OUTPUT = 128
INSTRUCTION = ("Answer in English using only the supplied excerpts. Include all required facts, "
               "steps or clauses and preserve relevant conditions. Give a concise answer. "
               "If the information is insufficient, answer Unanswerable.")


def sample(rows, limit, seed):
    if limit <= 0:
        return []
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    order = sorted(groups, key=lambda group: digest(group, seed))
    for group in order:
        groups[group].sort(key=lambda row: digest(row["id"], seed))
    selected = []
    for index in range(max(map(len, groups.values()), default=0)):
        for group in order:
            if index < len(groups[group]):
                selected.append(groups[group][index])
                if len(selected) == limit:
                    return selected
    return selected


def benchmark_set(docs, questions, domains, split, limit, maximum_docs, seed):
    chosen, documents = [], []
    for domain in domains:
        candidates = [row for row in questions if row["domain"] == domain and row["split"] == split]
        # Limit refusal questions where possible, then fill the target with the available labels.
        if domain == "contracts" or any(row["origin"] == "TechQA-RAG-Eval" for row in candidates):
            positive = [row for row in candidates if not row["unanswerable"]]
            negative = [row for row in candidates if row["unanswerable"]]
            positive_count = min(len(positive), limit - min(len(negative), max(1, limit // 5)))
            refusals = sample(negative, limit - positive_count, seed + "-no") if limit > positive_count else []
            selected = refusals + sample(positive, limit - len(refusals), seed + "-yes")
        else:
            selected = sample(candidates, limit, seed)
        remaining = sorted([doc for doc in docs.values() if doc["domain"] == domain and doc["split"] == split],
                           key=lambda doc: (digest(doc["id"], seed), doc["id"]))
        targets = {row["doc_id"] for row in selected}
        required = [doc for doc in remaining if doc["id"] in targets]
        distractors = [doc for doc in remaining if doc["id"] not in targets]
        if maximum_docs:
            distractors = distractors[:max(0, maximum_docs - len(required))]
        documents.extend(required + distractors)
        chosen.extend(selected)
    if not chosen or not documents:
        raise ValueError(f"No labeled data for {split} / {domains}")
    return documents, chosen


def evidence_hit(q, context):
    if not q["evidence"]:
        return None
    seen = defaultdict(list)
    for h in context["hits"]:
        if h["verbatim"]:
            seen[h["doc"]].append((h["left"], h["right"]))
    return any(all(not list(uncovered(a, b, seen[doc])) for doc, a, b in spans)
               for spans in q["evidence"])


def automatic_scores(q, context, answer):
    abstained = lexical_tokens(answer) in ([], ["unanswerable"], ["unknown"])
    references = [lexical_tokens(value) for value in q["answers"]]
    predicted = lexical_tokens(answer)
    f1 = float(abstained) if q["unanswerable"] else max(
        (word_f1(predicted, reference) for reference in references), default=0.0)
    target_docs = {span[0] for group in q["evidence"] for span in group}
    out = {"answer_f1": f1,
           "document_f1": search_scores({h["doc"] for h in context["hits"]}, target_docs)[2] if target_docs else None,
           "complete_evidence": evidence_hit(q, context), "abstained": abstained}
    return out


class Bench:
    def __init__(self, documents, questions, output, device, model):
        self.docs = {doc["id"]: doc for doc in documents}
        self.questions = questions
        self.path = output
        self.device = device
        self.embed = model
        self._units = None
        self.scores = {}
        self.texts = {}
        self.match_units = {}
        self.query_vectors = None
        self.signature = hashlib.sha256(json.dumps([documents, questions], ensure_ascii=False).encode()).hexdigest()

    @property
    def units(self):
        if self._units is None:
            self._units = {key: [span for span in sentences(doc) if doc["text"][slice(*span)].strip()]
                           for key, doc in self.docs.items()}
        return self._units

    def similarities(self, width):
        if width not in self.scores:
            path = self.path / f"boundaries-{width}.json"
            if path.exists():
                stored = read_json(path)
                if stored["signature"] == self.signature:
                    self.scores[width] = {key: np.array(values) for key, values in stored["scores"].items()}
                    return self.scores[width]
            print(f"{self.path.name}: computing semantic boundaries with window {width}", flush=True)
            documents = list(self.docs.values())
            values = {}
            for start in range(0, len(documents), 400):
                group = documents[start:start + 400]
                checkpoint = self.path / f"boundary_batches_{self.signature[:16]}" / f"w{width}-{start:05d}.json"
                if checkpoint.exists():
                    part = {key: np.array(scores) for key, scores in read_json(checkpoint).items()}
                else:
                    part = semantic_scores(group, self.units, self.embed, width)
                    write_json(checkpoint, {key: scores.tolist() for key, scores in part.items()}, compact=True)
                values.update(part)
                if len(documents) > 400 and (start % 2000 == 0 or start + len(group) == len(documents)):
                    print(f"{self.path.name}: window {width}, {start + len(group)}/{len(documents)} documents", flush=True)
            self.scores[width] = values
            write_json(path, {"signature": self.signature, "scores": {k: v.tolist() for k, v in values.items()}},
                       compact=True)
        return self.scores[width]

    def pieces(self, method):
        if method.kind == "proposition":
            inputs = []
            origins = []
            for doc in self.docs.values():
                text = doc["text"]
                for left, right in blocks(doc):
                    for a, b in pack_units(text, natural_units(text, left, right, 128), 128):
                        source = text[a:b].strip()
                        if source:
                            origins.append(Piece(doc["id"], a, b))
                            inputs.append(PropositionInput(doc["id"], len(origins), source,
                                                          f"Title: {doc['title']}. Content: {source}"))
            chunks, stats = propositions(inputs, self.device, self.path / "proposition_batch" / self.signature,
                                         Path(".cache/ragbench/converted-models"))
            return [replace(origins[chunk.parts[0][0] - 1], generated=chunk.text) for chunk in chunks], stats
        if method.kind == "matched" and method.protected not in self.match_units:
            self.match_units[method.protected] = {
                (doc["id"], left, right): sentence_spans(doc["text"], left, right)
                for doc in self.docs.values()
                for left, right in (blocks(doc) if method.protected else [(0, len(doc["text"]))])
            }
        return build_pieces(list(self.docs.values()), method, self.units,
                            self.similarities(method.buffer) if method.kind == "semantic" else None,
                            self.match_units.get(method.protected)), {}

    def vectors(self, texts):
        missing = list(dict.fromkeys(text for text in texts if text not in self.texts))
        if missing:
            for start in range(0, len(missing), 2048):
                batch = missing[start:start + 2048]
                vector = self.embed(batch)
                self.texts.update((key, value.copy()) for key, value in zip(batch, vector, strict=True))
                if len(missing) > 20000 and (start == 0 or start % 16384 == 0 or start + len(batch) == len(missing)):
                    print(f"{self.path.name}: embedded {start + len(batch)}/{len(missing)} new chunks", flush=True)
        result = np.stack([self.texts[text] for text in texts])
        if len(self.texts) > 85_000:
            self.texts.clear()
        return result

    def retrieve(self, method, *, past_only=False, document_methods=None, deduplicate=True):
        tag = method.name + ("-archival" if past_only else "")
        file = self.path / f"{tag}.retrieval.json"
        settings = {"method": asdict(method), "signature": self.signature, "past_only": past_only,
                    "device": self.device}
        if not deduplicate:
            settings["deduplicate"] = False
        if (method.kind == "routing") != (document_methods is not None):
            raise ValueError("A routed index requires one method per document")
        if document_methods is not None:
            if document_methods.keys() != self.docs.keys() or any(
                choice.kind not in {"fixed", "recursive", "structure"} for choice in document_methods.values()
            ):
                raise ValueError("Routing must cover every document with a supported chunker")
            settings["routes"] = {key: asdict(choice) for key, choice in document_methods.items()}
        if method.kind == "topic":
            settings["topic_recipe"] = hashlib.sha256(Path(topic_chunking.__file__).read_bytes()).hexdigest()
        if file.exists():
            saved = read_json(file)
            if saved["settings"] == settings:
                return saved
        start = perf_counter()
        if document_methods is None:
            pieces, audit = self.pieces(method)
        else:
            pieces = [piece for key, document in self.docs.items()
                      for piece in build_pieces([document], document_methods[key], {})]
            audit = {}
        texts = [piece_text(piece, self.docs) for piece in pieces]
        vectors = self.vectors(texts)
        summary = {**size_summary(pieces, self.docs), "vector_bytes": vectors.nbytes,
                   "index_seconds_cached": perf_counter() - start, "audit": audit}
        contexts = {}
        timings = []
        if self.query_vectors is None:
            self.query_vectors = self.embed([row["query"] for row in self.questions])
        neighbors = {key: tuple(map(tuple, zip(*spans))) for key, spans in self.units.items() if spans} if method.window else {}
        for i, q in enumerate(self.questions):
            start = perf_counter()
            scores = vectors @ self.query_vectors[i]
            ranked = np.argsort(-scores, kind="stable")
            eligible = (pieces[j] for j in ranked)
            if past_only and q["domain"] == "support":
                source = self.docs[q["doc_id"]]
                eligible = (part for part in eligible if self.docs[part.doc]["domain"] == "support"
                            and self.docs[part.doc]["group"] != source["group"]
                            and source["opened"] and self.docs[part.doc]["available_from"] < source["opened"])
            contexts[q["id"]] = pack_context(eligible, self.docs, neighbors, method.window, BUDGET, deduplicate=deduplicate)
            timings.append(perf_counter() - start)
        summary["p95_search_seconds"] = float(np.quantile(timings[1:] or timings, 0.95))
        saved = {"settings": settings, "index": summary, "contexts": contexts}
        write_json(file, saved, compact=True)
        score = self.coverage(saved)
        print(f"{self.path.name} / {tag}: {len(pieces)} chunks, coverage {score:.3f}", flush=True)
        return saved

    def coverage(self, saved):
        values = [value for q in self.questions
                  if (value := evidence_hit(q, saved["contexts"][q["id"]])) is not None]
        return mean(values) if values else 0

    def match_size(self, method):
        goal = size_summary(self.pieces(method)[0], self.docs)
        candidates = [replace(method, name="same_length", kind="matched", maximum=length, minimum=0)
                      for length in sorted({64, 128, 256, 384, 512, 768, 1024, int(goal["median_tokens"])})]
        def distance(value):
            summary = size_summary(self.pieces(value)[0], self.docs)
            return sum(abs(goal[stat] - summary[stat]) for stat in ("median_tokens", "q25_tokens", "q75_tokens"))

        return min(candidates, key=distance)


def order_candidates(benches, methods, trace):
    scores = []
    for method in methods:
        per_domain, chunks = {}, 0
        for domain, bench in benches.items():
            result = bench.retrieve(method)
            per_domain[domain] = bench.coverage(result)
            chunks += result["index"]["chunks"]
        row = {"method": asdict(method), "coverage": per_domain,
               "macro_coverage": mean(per_domain.values()), "chunks": chunks}
        trace.append(row)
        scores.append((row, method))
    return [method for _, method in sorted(scores, key=lambda value: (
        -value[0]["macro_coverage"], value[0]["chunks"], value[1].name))]


def tune(benches, quick, semantic_only=False):
    trace = []
    thresholds = (0.4, 0.55, 0.7)
    shares = (0.05, 0.1, 0.2)
    initial = []
    for buffer in (1, 3):
        # Equal-sized quantile samples from each corpus approximate their equal-weight CDF.
        support = np.concatenate([
            np.quantile(np.concatenate(list(bench.similarities(buffer).values())), np.linspace(0, 1, 1001))
            for bench in benches.values()])
        values = [*thresholds, *(float(np.quantile(support, fraction)) for fraction in shares)]
        for i, value in enumerate(values):
            initial.append(Method(f"boundary_w{buffer}_{i}", "semantic", threshold=value, buffer=buffer))
    boundaries = order_candidates(benches, initial, trace)
    best = boundaries[0]
    if best.threshold in {min(thresholds), max(thresholds)}:
        extra = 0.3 if best.threshold == min(thresholds) else 0.8
        boundaries = order_candidates(benches, [*boundaries[:2], replace(best, name="boundary_extended", threshold=extra)], trace)
    merged = [replace(method, maximum=maximum, minimum=minimum, protected=True,
                      name=f"{method.name}_min{minimum}_max{maximum}")
              for method, minimum, maximum in product(boundaries[:2], (0, 64, 128), (512, 1024))]
    selected = order_candidates(benches, merged, trace)
    overlap = [replace(method, overlap=value, name=f"{method.name}_o{value}")
               for method, value in product(selected[:2], (0, 64))]
    best_overlap = order_candidates(benches, overlap, trace)[0]
    window = [replace(best_overlap, name=f"semantic_window_{value}", window=value) for value in (0, 1, 3)]
    winner = order_candidates(benches, window, trace)[0]
    if semantic_only:
        return None, winner, (boundaries[0], selected[0], best_overlap), trace
    controls = tuple(replace(method, name=f"{method.name}_w{value}", window=value)
                     for method, value in product((BASE, RECURSIVE), (1, 3)))
    if not quick:
        for kind, length, overlap_pct in product(("fixed", "recursive"), (256, 512, 1024), (0, 10)):
            controls += (Method(f"{kind}_{length}_overlap{overlap_pct}", kind, length, int(length * overlap_pct / 100)),)
    all_candidates = [*STANDARD, winner, *controls]
    contender = next(method for method in order_candidates(benches, all_candidates, trace) if method != BASE)
    return contender, winner, (boundaries[0], selected[0], best_overlap), trace


def generate(qs, contexts, model, directory, method, shared=None, *, instruction=INSTRUCTION):
    saved = directory / f"{method}.answers.json"
    signature = hashlib.sha256(json.dumps(
        contexts if instruction == INSTRUCTION else [contexts, instruction], ensure_ascii=False
    ).encode()).hexdigest()
    existing = read_json(saved) if saved.exists() else {}
    values = existing.get("answers", {}) if existing.get("signature") == signature else {}
    if shared is None:
        shared = {}
    keys = {q["id"]: (q["query"], contexts[q["id"]]["text"]) for q in qs}
    for q in qs:
        identifier = q["id"]
        if identifier in values:
            shared[keys[identifier]] = values[identifier]
        elif keys[identifier] in shared:
            values[identifier] = shared[keys[identifier]]
    missing = [q for q in qs if q["id"] not in values]
    for i in range(0, len(missing), 48):
        batch = missing[i:i + 48]
        answers = model.generate([q["query"] for q in batch], [contexts[q["id"]]["text"] for q in batch],
                                 instruction=instruction, max_new_tokens=MAX_OUTPUT,
                                 batch_limit=(24, 28_000) if model.device == "cuda" else None)
        for q, answer in zip(batch, answers, strict=True):
            values[q["id"]] = answer
            shared[keys[q["id"]]] = answer
        write_json(saved, {"signature": signature, "answers": values}, compact=True)
    if not saved.exists() or not missing and values != existing.get("answers"):
        write_json(saved, {"signature": signature, "answers": values}, compact=True)
    return values


def domain_rows(bench, settings, *, diagnostics=True):
    methods = [Method(**values) for values in settings]
    for method in methods:
        result = bench.retrieve(method)
        yield method.name, result["index"], result["contexts"]
    if diagnostics:
        contexts = {}
        for q in bench.questions:
            alternatives = [pack_context((Piece(*coordinates) for coordinates in group),
                                         bench.docs, {}, budget=BUDGET) for group in q["evidence"]]
            selected = max(alternatives, key=lambda value: bool(evidence_hit(q, value)),
                           default={"text": "", "hits": [], "tokens": 0})
            contexts[q["id"]] = {**selected, "gold_exceeds_budget": bool(alternatives)
                                 and not bool(evidence_hit(q, selected))}
        yield "oracle", {}, contexts


def review_packet(rows, output, folder="review"):
    directory = output / folder
    directory.mkdir(parents=True, exist_ok=True)
    packets, per_question = {}, defaultdict(set)
    for row in rows:
        key = digest(json.dumps([row["id"], row["answer"], row["context"]["text"]], ensure_ascii=False))[:24]
        row["review_id"] = key
        per_question[row["domain"], row["id"]].add(key)
        if key not in packets:
            packets[key] = {"id": key, "question": row["query"], "references": row["references"],
                            "answer": row["answer"], "context": row["context"]["text"],
                            "unanswerable": row["unanswerable"], "score": "", "notes": ""}
    with (directory / "blind.jsonl").open("w", encoding="utf-8") as file:
        for key in sorted(packets, key=lambda k: digest(k, "review")):
            file.write(json.dumps(packets[key], ensure_ascii=False) + "\n")
    secondary = set()
    for domain in {domain for domain, _ in per_question}:
        question_ids = sorted([key for key in per_question if key[0] == domain],
                              key=lambda key: digest(key[1], "review-second"))
        for key in question_ids[:(len(question_ids) + 4) // 5]:
            secondary.update(per_question[key])
    with (directory / "second.jsonl").open("w", encoding="utf-8") as file:
        for key in sorted(secondary, key=lambda k: digest(k, "review-second-items")):
            file.write(json.dumps(packets[key], ensure_ascii=False) + "\n")
    scorefile = directory / "scores.csv"
    previous = {}
    if scorefile.exists():
        with scorefile.open(encoding="utf-8-sig", newline="") as file:
            previous = {row["id"]: row for row in csv.DictReader(file)}
    with scorefile.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "score", "notes"])
        writer.writerows((key, previous.get(key, {}).get("score", ""), previous.get(key, {}).get("notes", ""))
                         for key in sorted(packets))


def dev_packet(benches, names, output, device):
    prepared = {}
    for domain, bench in benches.items():
        prepared[domain] = [(method, value["contexts"]) for method in names
                            if (value := read_json(bench.path / f"{method}.retrieval.json"))]
    answerer = Answerer(device)
    rows = []
    for domain, variants in prepared.items():
        qs = benches[domain].questions
        for name, contexts in variants:
            values = generate(qs, contexts, answerer, benches[domain].path, name)
            for q in qs:
                rows.append({"id": q["id"], "group": q["group"], "domain": domain, "method": name,
                             "query": q["query"], "references": q["answers"], "unanswerable": q["unanswerable"],
                             "answer": values[q["id"]], "context": contexts[q["id"]]})
    review_packet(rows, output, "dev_review")
    write_json(output / "dev_per_question.json", rows, compact=True)


def freeze_compact(root, dev_run, output):
    domains = ("papers", "contracts", "docs", "support")
    questions = {q["id"]: q for q in read_json(root / "questions.json") if q["split"] == "dev"}
    trace = []
    for window in (0, 1, 3):
        name = f"semantic_window_{window}"
        coverages, sizes, configs = {}, [], []
        for domain in domains:
            path = dev_run / "dev" / domain / f"{name}.retrieval.json"
            row = read_json(path)
            contexts = row["contexts"]
            values = [evidence_hit(questions[identifier], context) for identifier, context in contexts.items()]
            coverages[domain] = mean(value for value in values if value is not None)
            sizes.append(row["index"]["median_tokens"])
            configs.append(row["settings"]["method"])
        if any(config != configs[0] for config in configs[1:]):
            raise ValueError(f"{name} has inconsistent dev configurations")
        trace.append({"method": configs[0], "coverage": coverages, "macro_coverage": mean(coverages.values()),
                      "median_tokens_by_domain": dict(zip(domains, sizes, strict=True))})
    best = max(trace, key=lambda row: (row["macro_coverage"], -row["method"]["window"]))
    tuned = Method(**best["method"])
    length = max(64, min(tuned.maximum, round(float(np.median(list(best["median_tokens_by_domain"].values()))))))
    control = replace(tuned, name="same_length", kind="matched", maximum=length, minimum=0)
    lock = {"selection_basis": "dev_full_evidence", "contender": tuned.name, "semantic": tuned.name,
            "methods": [asdict(method) for method in (*STANDARD, tuned, control, TOPIC)],
            "trace": trace, "dev_domains": list(domains), "pilot": True}
    write_json(output / "frozen.json", lock)
    print(f"Compact test locked: {tuned.name}, sentence packing limit {length}", flush=True)


def run(args):
    if args.stage == "compact-lock":
        freeze_compact(args.root, args.reuse_dev, args.output)
        return
    docs, qs = (read_json(args.root / name) for name in ("documents.json", "questions.json"))
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    if device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.manual_seed(20261206)
    embed = Embedder(device)
    if args.stage == "domain-dev":
        lock = read_json(args.output / "frozen.json")
        if lock["selection_basis"] not in {"blind_review", "dev_full_evidence"}:
            raise ValueError("Freeze the common method before opening the held-out services dev split")
        local = {}
        for domain in DOMAINS:
            ds, questions = benchmark_set(docs, qs, [domain], "dev", args.limit, args.max_docs, args.seed)
            bench = Bench(ds, questions, args.output / "dev" / f"{domain}_local", device, embed)
            _, winner, _, trace = tune({domain: bench}, args.quick, semantic_only=True)
            local[domain] = {"method": asdict(replace(winner, name="semantic_domain")),
                             "dev_documents": [doc["id"] for doc in ds], "dev_questions": [q["id"] for q in questions],
                             "selection_basis": "domain dev complete evidence", "trace": trace}
        write_json(args.output / "domains_frozen.json", local)
        return
    lock = None
    if args.stage == "test":
        lock = read_json(args.output / "frozen.json")
        if not args.quick and lock["selection_basis"] not in {"blind_review", "dev_full_evidence"}:
            raise ValueError("Freeze the selection from the dev split before opening the test")
        if not any(cfg["name"] == TOPIC.name for cfg in lock["methods"]):
            lock["methods"].append(asdict(TOPIC))
        if args.method and not any(cfg["name"] == args.method for cfg in lock["methods"]):
            raise ValueError(f"{args.method} is absent from the frozen methods")
        scope_path = args.output / "test_scope.json"
        if scope_path.exists() and read_json(scope_path).get("method") != args.method:
            raise ValueError("Use a separate output directory for a different method selection")
        write_json(scope_path, {"pilot": args.quick or bool(args.max_docs), "question_limit": args.limit,
                                "document_limit": args.max_docs, "seed": args.seed, "method": args.method})
    domains = ("papers", "contracts", "docs", "support") if args.stage == "dev" else DOMAINS
    split = "dev" if args.stage == "dev" else "test"
    benches = {}
    for domain in domains:
        if not any(q["domain"] == domain and q["split"] == split for q in qs):
            print(f"{domain}: no labels for {split}", flush=True)
            continue
        ds, questions = benchmark_set(docs, qs, [domain], split, args.limit, args.max_docs, args.seed)
        print(f"{split} / {domain}: {len(ds)} documents, {len(questions)} questions", flush=True)
        benches[domain] = Bench(ds, questions, args.output / split / domain, device, embed)
        write_json(args.output / split / domain / "selection.json",
                   {"documents": [d["id"] for d in ds], "questions": [q["id"] for q in questions]})
    if not benches:
        raise ValueError("The chosen split has no labeled domains")
    if args.stage == "dev":
        contender, semantic, ablations, trace = tune(benches, args.quick)
        finalists = [semantic]
        if not args.quick and not args.select_by_evidence:
            finalists += [Method(**row["method"]) for row in sorted(trace,
                key=lambda row: -row["macro_coverage"]) if row["method"]["kind"] == "semantic"
                and row["method"]["name"] != semantic.name][:2]
        matched_by_semantic = {}
        for method in finalists:
            matched_lengths = [bench.match_size(method).maximum for bench in benches.values()]
            matched_by_semantic[method.name] = asdict(replace(
                method, name="same_length", kind="matched", maximum=int(np.median(matched_lengths)), minimum=0))
        matched = Method(**matched_by_semantic[semantic.name])
        settings = [*STANDARD, contender, *ablations, semantic, matched]
        settings += [replace(method, name=f"{method.name}_w{size}", window=size)
                     for method, size in product((BASE, RECURSIVE), (1, 3))]
        if not args.quick:
            settings.append(Method("proposition", "proposition"))
            settings.extend(finalists)
        if args.select_by_evidence:
            settings.extend(replace(semantic, name=f"semantic_control_w{width}", window=width)
                            for width in (0, 1, 3) if width != semantic.window)
        candidate_names = {method.name for method in (*STANDARD, contender, *finalists)}
        unique = {method.name: asdict(method) for method in settings}
        lock = {"selection_basis": ("dev_full_evidence" if args.select_by_evidence
                                    else "macro dev complete evidence, provisional"),
                "contender": contender.name, "semantic": semantic.name, "methods": list(unique.values()),
                "trace": trace, "environment": environment(device), "dev_domains": sorted(benches),
                "pilot": args.quick or bool(args.max_docs), "candidate_names": sorted(candidate_names),
                "semantic_names": sorted(method.name for method in finalists),
                "matched_by_semantic": matched_by_semantic,
                "dev_chunk_counts": {row["method"]["name"]: row["chunks"] for row in trace}}
        write_json(args.output / "frozen.json", lock)
        print(f"Dev selection ({lock['selection_basis']}): {contender.name}, {semantic.name}", flush=True)
        if not args.quick and not args.select_by_evidence:
            del embed
            for bench in benches.values():
                bench.embed = None
                bench.texts.clear()
            torch.cuda.empty_cache()
            dev_packet(benches, sorted(candidate_names | {BASE.name}), args.output, device)
        return
    results = {}
    local_settings = args.output / "domains_frozen.json"
    local = read_json(local_settings) if local_settings.exists() else {}
    for domain, bench in benches.items():
        methods = lock["methods"] + ([local[domain]["method"]] if domain in local else [])
        if args.method:
            methods = [cfg for cfg in methods if cfg["name"] == args.method]
        results[domain] = list(domain_rows(bench, methods, diagnostics=not args.method))
    ds = [doc for bench in benches.values() for doc in bench.docs.values()]
    questions = [q for bench in benches.values() for q in bench.questions]
    mixed = Bench(ds, questions, args.output / "test" / "mixed", device, embed)
    pair = [cfg for cfg in lock["methods"] if cfg["name"] in {BASE.name, lock["contender"]}]
    mixed_names = {BASE.name, lock["contender"], TOPIC.name}
    mixed_methods = [cfg for cfg in lock["methods"] if cfg["name"] in mixed_names
                     and (not args.method or cfg["name"] == args.method)]
    if mixed_methods:
        results["mixed"] = list(domain_rows(mixed, mixed_methods, diagnostics=False))
    q_by_domain = {domain: tuple(bench.questions) for domain, bench in benches.items()}
    q_by_domain["mixed"] = questions
    archival_methods = [cfg for cfg in pair if not args.method or cfg["name"] == args.method]
    if archival_methods and "support" in benches and all(doc["available_from"] and doc.get("opened")
                                                        for doc in benches["support"].docs.values()):
        bench = benches["support"]
        results["support_archival"] = []
        for cfg in archival_methods:
            method = Method(**cfg)
            result = bench.retrieve(method, past_only=True)
            results["support_archival"].append((method.name, result["index"], result["contexts"]))
        q_by_domain["support_archival"] = bench.questions
    for bench in [*benches.values(), mixed]:
        bench.embed = None
        bench.texts.clear()
    del benches, mixed, embed
    torch.cuda.empty_cache()
    answerer = Answerer(device)
    rows = []
    summary = {}
    answer_cache = {}
    for domain, variants in results.items():
        summary[domain] = {}
        for name, index, contexts in variants:
            batch = q_by_domain[domain]
            if args.diagnostic_limit and name not in {BASE.name, lock["contender"], TOPIC.name}:
                batch = sample(batch, args.diagnostic_limit, args.seed + "-diagnostics")
                contexts = {q["id"]: contexts[q["id"]] for q in batch}
            values = generate(batch, contexts, answerer, args.output / "test" / domain, name, answer_cache)
            print(f"{domain} / {name}: {len(values)} answers", flush=True)
            method_rows = []
            for q in batch:
                answer = values[q["id"]]
                context = contexts[q["id"]]
                scores = automatic_scores(q, context, answer) if domain != "support_archival" else {}
                method_rows.append({"id": q["id"], "group": q["group"], "domain": domain, "method": name,
                                    "query": q["query"], "origin": q["origin"], "references": q["answers"],
                                    "unanswerable": q["unanswerable"], "answer": answer, "context": context,
                                    "output_token_limit_proxy": len(answerer.tokenizer.encode(answer, add_special_tokens=False)) >= MAX_OUTPUT,
                                    **scores})
            rows.extend(method_rows)
            averages = {}
            for field in ("answer_f1", "document_f1", "complete_evidence", "abstained", "output_token_limit_proxy"):
                present = [row[field] for row in method_rows if row.get(field) is not None]
                averages[field] = mean(present) if present else None
            summary[domain][name] = {"questions": len(batch), "groups": len({q["group"] for q in batch}),
                                     "mean_context_tokens": mean(value["tokens"] for value in contexts.values()),
                                     **averages, **index}
            write_json(args.output / "metrics_in_progress.json", summary)
    review_packet(rows, args.output)
    write_json(args.output / "per_question.json", rows, compact=True)
    write_json(args.output / "metrics.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "domain-dev", "test", "compact-lock"))
    parser.add_argument("--root", type=Path, default=Path("data/extension"))
    parser.add_argument("--output", type=Path, default=Path(".cache/extension/run"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--method", help="Run just one method from the frozen test, using the same selection.")
    parser.add_argument("--reuse-dev", type=Path, help="Reuse a larger run's completed dev window comparisons.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-docs", type=int, default=0, help="Pilot only. Retain all target documents.")
    parser.add_argument("--diagnostic-limit", type=int, default=0,
                        help="Use one shared question subset for additional test methods.")
    parser.add_argument("--seed", default="extension-frozen-20261206")
    parser.add_argument("--quick", action="store_true", help="Skip the extra baseline grid and Proposition.")
    parser.add_argument("--select-by-evidence", action="store_true",
                        help="Freeze dev settings by complete evidence coverage for automatic evaluation.")
    args = parser.parse_args()
    args.limit = args.limit if args.limit is not None else (200 if args.stage == "test" else 60)
    if args.limit < 2 or args.max_docs < 0 or args.diagnostic_limit < 0:
        parser.error("--limit must be at least 2 and optional caps must be non-negative")
    if args.select_by_evidence and (args.stage != "dev" or args.quick or args.max_docs):
        parser.error("--select-by-evidence requires the uncapped dev stage")
    if args.stage == "compact-lock" and args.reuse_dev is None:
        parser.error("compact-lock requires --reuse-dev")
    if args.method and args.stage != "test":
        parser.error("--method requires the test stage")
    run(args)


if __name__ == "__main__":
    main()
