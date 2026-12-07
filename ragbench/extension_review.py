import argparse
import csv
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import numpy as np

from .extension_chunking import BASE, TOPIC, Method
from .extension_data import DOMAINS
from .io import read_json, write_json


def read_scores(path):
    results = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            verdict = row["score"].strip()
            if verdict:
                if verdict not in {"0", "1"} or row["id"] in results:
                    raise ValueError(f"Invalid or duplicate verdict for {row['id']}")
                results[row["id"]] = int(verdict)
    return results


def paired_effect(records, seed=20261206, repeats=5000):
    by_domain = defaultdict(lambda: defaultdict(list))
    for domain, group, baseline, other in records:
        by_domain[domain][group].append(other - baseline)
    rng = np.random.default_rng(seed)
    results, distributions = {}, []
    for domain, groups in sorted(by_domain.items()):
        differences = np.array([sum(values) for values in groups.values()])
        sizes = np.array([len(values) for values in groups.values()])
        draws = rng.integers(len(sizes), size=(repeats, len(sizes)))
        effects = differences[draws].sum(1) / sizes[draws].sum(1)
        alpha = 0.05 / (2 * len(by_domain))
        results[domain] = {"n": int(sizes.sum()), "groups": len(sizes),
                           "delta": float(differences.sum() / sizes.sum()),
                           "simultaneous_95": np.quantile(effects, [alpha, 1 - alpha]).tolist()}
        distributions.append(effects)
    if not results:
        return {"domains": {}, "macro": None}
    bootstrap = np.array(distributions).mean(axis=0)
    return {"domains": results,
            "macro": {"delta": mean(row["delta"] for row in results.values()),
                      "ci_95": np.quantile(bootstrap, [0.025, 0.975]).tolist()}}


def summarize_rows(rows, scores, comparator, *, metric=None, baseline=BASE.name):
    controls, aggregates = {}, defaultdict(list)
    for item in rows:
        if item["domain"] not in DOMAINS:
            continue
        value = item.get(metric) if metric else scores.get(item["review_id"])
        if value is None:
            continue
        key = (item["domain"], item["id"], item["group"])
        controls.setdefault(key, {})[item["method"]] = value
        aggregates[item["domain"], item["method"], item["unanswerable"]].append(value)
    paired = [(domain, group, values[baseline], values[comparator])
              for (domain, _, group), values in controls.items() if {baseline, comparator} <= values.keys()]
    comparisons = paired_effect(paired)
    table = [{"domain": domain, "method": method, "unanswerable": absent,
              "n": len(values), "mean": mean(values)}
             for (domain, method, absent), values in sorted(aggregates.items())]
    return {"effects": comparisons, "table": table}


def freeze_from_dev(run, scores):
    if (run / "test_scope.json").exists():
        raise ValueError("This run has already opened its test. Freeze another configuration in a separate run.")
    lock = read_json(run / "frozen.json")
    rows = read_json(run / "dev_per_question.json")
    by_method = defaultdict(lambda: defaultdict(list))
    by_method_and_domain = defaultdict(list)
    for row in rows:
        if row["review_id"] not in scores:
            raise ValueError("Complete the blind dev scores before locking the final comparison")
        value = scores[row["review_id"]]
        by_method[row["method"]][row["domain"]].append(value)
        by_method_and_domain[row["domain"], row["method"]].append(value)
    dev_domains = set(lock["dev_domains"])
    macro = {name: mean(mean(values) for values in domains.values())
             for name, domains in by_method.items() if set(domains) == dev_domains}
    if len(macro) < 2:
        raise ValueError("Need at least two methods with complete dev domain coverage")
    shortlist = [name for name in macro if name != BASE.name and name in lock["candidate_names"]]
    lock["contender"] = max(shortlist, key=lambda name: (macro[name], -lock["dev_chunk_counts"][name], name))
    semantic = [name for name in macro if name in lock["semantic_names"]]
    lock["semantic"] = max(semantic, key=lambda name: (macro[name], -lock["dev_chunk_counts"][name], name))
    lock["selection_basis"] = "blind_review"
    lock["dev_reviewed_means"] = macro
    lock["methods"] = [cfg if cfg["name"] != "same_length" else lock["matched_by_semantic"][lock["semantic"]]
                       for cfg in lock["methods"] if not cfg["name"].startswith("semantic_control_w")]
    chosen = next(Method(**cfg) for cfg in lock["methods"] if cfg["name"] == lock["semantic"])
    lock["methods"].extend(asdict(replace(chosen, name=f"semantic_control_w{width}", window=width))
                           for width in (0, 1, 3) if width != chosen.window)
    write_json(run / "frozen.json", lock)
    print(f"Frozen comparison: {lock['contender']}; tuned Semantic: {lock['semantic']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    run = args.run
    review = "dev_review" if args.freeze else "review"
    scores = read_scores(args.scores or run / review / "scores.csv")
    if args.freeze:
        freeze_from_dev(run, scores)
        return
    rows = read_json(run / "per_question.json")
    lock = read_json(run / "frozen.json")
    contender = lock["contender"]
    automatic = summarize_rows(rows, {}, contender, metric="answer_f1")
    reviewed = summarize_rows(rows, scores, contender)
    metrics = read_json(run / "metrics.json")
    comparison = reviewed["effects"]
    semantic = lock["semantic"]
    contrasts = {}
    for method in dict.fromkeys(("semantic_070", "same_length", TOPIC.name, "semantic_domain", "semantic_control_w0",
                                 "semantic_control_w1", "semantic_control_w3", BASE.name, "oracle")):
        if method != semantic and any(row["method"] == method for row in rows):
            contrasts[method] = {
                "by_words": summarize_rows(rows, {}, semantic, metric="answer_f1", baseline=method)["effects"],
                "complete_evidence": summarize_rows(rows, {}, semantic, metric="complete_evidence",
                                                     baseline=method)["effects"],
                "blind": summarize_rows(rows, scores, semantic, baseline=method)["effects"],
            }
    required = {row["review_id"] for row in rows
                if row["domain"] in DOMAINS and row["method"] in {BASE.name, contender}}
    scope_path = run / "test_scope.json"
    scope = read_json(scope_path) if scope_path.exists() else {"pilot": True}
    eligible = (lock["selection_basis"] == "blind_review" and not lock.get("pilot") and not scope["pilot"]
                and required <= scores.keys()
                and set(comparison["domains"]) == set(DOMAINS))
    cost = {}
    if eligible:
        for domain in DOMAINS:
            baseline, variant = metrics[domain][BASE.name], metrics[domain][contender]
            cost[domain] = {"vector_size_ratio": variant["vector_bytes"] / baseline["vector_bytes"],
                            "p95_ratio": variant["p95_search_seconds"] / baseline["p95_search_seconds"]}
    change = (eligible and comparison["macro"]["ci_95"][0] > 0.02
              and all(value["simultaneous_95"][0] > -0.05 for value in comparison["domains"].values())
              and all(value["vector_size_ratio"] <= 2 and value["p95_ratio"] <= 1.25 for value in cost.values()))
    agreement = None
    if args.second:
        second = read_scores(args.second)
        shared = scores.keys() & second.keys()
        agreement = {"duplicate_reviews": len(shared),
                     "agreement": mean(scores[key] == second[key] for key in shared) if shared else None}
    topic_comparison = ({"topic_vs_fixed_512": {
        metric: summarize_rows(rows, {}, TOPIC.name, metric=metric)["effects"]
        for metric in ("answer_f1", "document_f1", "complete_evidence")
    }} if any(row["method"] == TOPIC.name for row in rows) else {})
    write_json(run / "comparison.json", {"contender": contender, "automatic_answer_f1": automatic,
                                       "semantic": semantic, "semantic_minus": contrasts,
                                       "blind": reviewed, "agreement": agreement, "cost": cost,
                                       "required_blind_items": len(required), "rated_items": len(required & scores.keys()),
                                       "decision": contender if change else ("keep_fixed_512" if eligible else "pending"),
                                       **topic_comparison})


if __name__ == "__main__":
    main()
