import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, MultipleLocator, NullLocator, PercentFormatter

from .io import read_json

LABELS = {
    "fixed_512": "Fixed 512",
    "fixed_1024": "Fixed 1024",
    "recursive_512": "Recursive 512",
    "semantic": "Semantic",
    "structure": "Structure",
    "page": "Page",
    "proposition": "Proposition",
    "topic_based": "Topic-Based",
    "semantic_bounded_1024_pages": "Semantic Bounded",
    "proposition_grouped_768_pages": "Proposition Grouped",
    "agentic": "Agentic Routing",
}
COLORS = {"adaptive": "#583AA3", "strict": "#087C74", "ink": "#24203B", "grid": "#E7E3EE"}
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#BDB5CC", "axes.labelcolor": COLORS["ink"],
    "text.color": COLORS["ink"], "xtick.color": COLORS["ink"], "ytick.color": COLORS["ink"],
    "figure.facecolor": "white", "savefig.facecolor": "white", "axes.axisbelow": True,
}


def rows_by_mode(summary: dict, mode: str) -> dict:
    return {row["strategy"]: row for row in summary["scores"] if row["mode"] == mode}


def available_strategies(summary: dict) -> list[str]:
    return [strategy for strategy in LABELS if strategy in summary["index"]]


def metrics_heatmap(summary: dict):
    groups = (
        ("Поиск статей", (
            ("document_precision", "Точность"), ("document_recall", "Полнота"), ("document_f1", "F1"),
        )),
        ("Поиск страниц", (
            ("page_precision", "Точность"), ("page_recall", "Полнота"), ("page_f1", "F1"),
        )),
        ("Ответ и опора", (
            ("answer_f1", "F1"), ("exact_match", "Точное\nсовпадение"),
            ("literal_grounding", "Буквальная\nопора"), ("reference_visible", "Эталон\nв контексте"),
        )),
    )
    adaptive = rows_by_mode(summary, "adaptive")
    ordered = sorted(available_strategies(summary), key=lambda strategy: adaptive[strategy]["answer_f1"], reverse=True)
    colors = LinearSegmentedColormap.from_list("metric_scale", ("#E89D97", "#FFF7E8", "#72B498"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(groups), sharey=True, width_ratios=[len(columns) for _, columns in groups],
            figsize=(11.7, 2.3 + len(ordered) * 0.3), layout="constrained",
        )
        fig.get_layout_engine().set(w_pad=0.085, h_pad=0.07)
        for axis, (heading, columns) in zip(axes, groups, strict=True):
            values = np.array([[adaptive[strategy][key] for key, _ in columns] for strategy in ordered])
            cells = axis.imshow(values, cmap=colors, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            axis.spines["bottom"].set_visible(False)
            axis.xaxis.tick_top()
            axis.set_xticks(range(len(columns)), [label for _, label in columns], fontsize=10)
            axis.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
            axis.set_yticks(np.arange(len(ordered) + 1) - 0.5, minor=True)
            axis.tick_params(which="both", length=0)
            axis.grid(which="minor", color="white", linewidth=1.5)
            axis.set_title(heading, y=1.16, pad=4, fontsize=11.5, weight="bold")
            maxima = values.max(axis=0)
            for (row, column), value in np.ndenumerate(values):
                axis.text(
                    column, row, f"{value:.3f}".replace(".", ","), ha="center", va="center",
                    fontweight="bold" if value == maxima[column] else "normal",
                )
        axes[0].set_yticks(range(len(ordered)), [LABELS[strategy] for strategy in ordered])
        fig.suptitle(f"QASPER · адаптивное k · {summary['corpus']['questions']} вопросов", weight="bold")
        fig.colorbar(
            cells, ax=axes, location="bottom", shrink=0.58, aspect=30, pad=0.04,
            ticks=np.linspace(0, 1, 5), format=FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")),
            label="Значение метрики",
        )
        return fig


def scorecard_heatmap(scorecard: dict):
    metrics = ("document_f1", "page_f1", "accuracy", "groundedness")
    table = scorecard["tables"]["short"]
    ordered = sorted(table, key=lambda member: table[member]["accuracy"], reverse=True)
    values = np.asarray([[table[member][key] for key in metrics] for member in ordered])
    scale = LinearSegmentedColormap.from_list("scorecard_scale", ("#E89D97", "#FFF7E8", "#72B498"))
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(8.5, 1.65 + 0.41 * len(ordered)), layout="constrained")
        cells = axis.imshow(values, cmap=scale, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        axis.set_title(f"QASPER · адаптивное k · {table['fixed_512']['questions']} вопросов", loc="left", pad=25,
                       weight="bold")
        axis.xaxis.tick_top()
        axis.set_xticks(range(len(metrics)), ["Doc F1", "Page F1", "Accuracy", "Groundedness"])
        axis.set_yticks(range(len(ordered)), [LABELS[name] for name in ordered])
        axis.set_xticks(np.arange(len(metrics) + 1) - 0.5, minor=True)
        axis.set_yticks(np.arange(len(ordered) + 1) - 0.5, minor=True)
        axis.tick_params(which="both", length=0)
        axis.set_axisbelow(False)
        axis.grid(which="minor", color="white", linewidth=1.5)
        for (row, column), value in np.ndenumerate(values):
            axis.text(column, row, f"{value:.3f}", va="center", ha="center",
                      fontweight="bold" if value == values[:, column].max() else "normal")
        fig.colorbar(cells, ax=axis, location="bottom", shrink=0.63, pad=0.045, aspect=32,
                     ticks=np.linspace(0, 1, 5), label="Значение метрики")
        return fig


def answer_plot(summary: dict):
    adaptive = rows_by_mode(summary, "adaptive")
    strict = rows_by_mode(summary, "strict")
    ordered = sorted(available_strategies(summary), key=lambda strategy: adaptive[strategy]["answer_f1"], reverse=True)
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(8.8, 1.65 + len(ordered) * 0.36), layout="constrained")
        for y, strategy in enumerate(ordered):
            a, b = [rows[strategy]["answer_f1"] for rows in (adaptive, strict)]
            axis.plot([a, b], [y, y], color="#BDB5CC", linewidth=2, zorder=2)
            axis.scatter(a, y - 0.075, color=COLORS["adaptive"], s=56, zorder=3)
            axis.scatter(b, y + 0.075, color=COLORS["strict"], marker="D", s=43, zorder=3)
        control = rows_by_mode(summary, "control")["no_context"]["answer_f1"]
        axis.axvline(control, color="#7C758A", linestyle="--", linewidth=1.1)
        axis.scatter([], [], color=COLORS["adaptive"], s=56, label="Адаптивное k")
        axis.scatter([], [], color=COLORS["strict"], marker="D", s=43, label="Лимит 2 000")
        axis.plot([], [], color="#7C758A", linestyle="--", label="Без контекста")
        axis.set_yticks(range(len(ordered)), [LABELS[strategy] for strategy in ordered])
        axis.invert_yaxis()
        upper = max(row["answer_f1"] for row in [*adaptive.values(), *strict.values()])
        axis.set_xlim(0, min(1.0, max(0.6, np.ceil((upper + 0.06) * 10) / 10)))
        axis.xaxis.set_major_locator(MultipleLocator(0.1))
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="x", color=COLORS["grid"])
        axis.tick_params(axis="y", length=0)
        axis.set_xlabel(f"Средний токенный F1 ответа, {summary['corpus']['questions']} вопросов")
        axis.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=3, frameon=False, handlelength=1.4)
        return fig


def granularity_plot(summary: dict):
    metrics = (
        ("document_f1", "F1\nпо статьям", "center"),
        ("document_precision", "Точность\nпо статьям", "left"),
        ("document_recall", "Полнота\nпо статьям", "left"),
        ("page_recall", "Полнота\nпо страницам", "center"),
        ("page_f1", "F1\nпо страницам", "right"),
        ("answer_f1", "F1\nответа", "right"),
    )
    strategies = (
        ("fixed_512", "Fixed 512", "#635197", "o"),
        ("fixed_1024", "Fixed 1024", "#168275", "s"),
        ("recursive_512", "Recursive 512", "#B45527", "D"),
        ("topic_based", "Topic-Based", "#365D81", "^"),
        ("semantic_bounded_1024_pages", "Semantic Bounded", "#995168", "P"),
        ("proposition_grouped_768_pages", "Proposition Grouped", "#303B48", "X"),
    )
    adaptive = rows_by_mode(summary, "adaptive")
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    closed_angles = np.append(angles, angles[0])
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(8.2, 5.85), subplot_kw={"projection": "polar"}, layout="constrained")
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(angles, [label for _, label, _ in metrics])
        for label, (_, _, alignment) in zip(axis.get_xticklabels(), metrics, strict=True):
            label.set_horizontalalignment(alignment)
        axis.tick_params(axis="x", pad=11)
        axis.set_ylim(0, 1)
        axis.set_rgrids((0.25, 0.5, 0.75, 1), ("0,25", "0,50", "0,75", "1"), angle=325, fontsize=9)
        axis.grid(color=COLORS["grid"], linewidth=1)
        axis.spines["polar"].set_color(COLORS["grid"])
        for strategy, name, color, marker in strategies:
            if strategy not in adaptive:
                continue
            scores = [adaptive[strategy][key] for key, _, _ in metrics]
            k = summary["index"][strategy]["adaptive_k"]
            axis.plot(
                closed_angles, [*scores, scores[0]], color=color, marker=marker, markersize=4.5, linewidth=1.8,
                label=f"{name} (k = {k})",
            )
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                    ncol=2, frameon=False)
        fig.suptitle(f"QASPER · адаптивное k · {summary['corpus']['questions']} вопросов", weight="bold")
        return fig


def retrieval_plot(summary: dict):
    rows = rows_by_mode(summary, "adaptive")
    strategies = available_strategies(summary)
    positions = np.arange(len(strategies))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.6, 1.6 + len(strategies) * 0.35), layout="constrained")
        for axis, key, heading, color in zip(
            axes, ("page_recall", "document_precision"),
            ("Полнота по страницам", "Точность по документам"),
            (COLORS["adaptive"], COLORS["strict"]), strict=True,
        ):
            axis.barh(positions, [rows[strategy][key] for strategy in strategies], height=0.56, color=color)
            axis.set_title(heading, loc="left", pad=12, fontsize=11, weight="bold")
            axis.set_xlim(0, 1.08)
            axis.set_xticks(np.arange(0, 1.1, 0.25), ["0%", "25%", "50%", "75%", "100%"])
            axis.grid(axis="x", color=COLORS["grid"])
            axis.tick_params(axis="y", length=0)
            for y, strategy in enumerate(strategies):
                value = rows[strategy][key]
                axis.text(value + 0.025, y, f"{value:.0%}", va="center", fontsize=9)
        axes[0].set_yticks(positions, [LABELS[strategy] for strategy in strategies])
        axes[0].invert_yaxis()
        fig.supxlabel(f"Адаптивное k, {summary['corpus']['questions']} вопросов", fontsize=10)
        return fig


def page_precision_recall_plot(summary: dict):
    rows = rows_by_mode(summary, "adaptive")
    label_positions = {
        "fixed_512": (-13, -17, "right"),
        "fixed_1024": (0, 13, "center"),
        "recursive_512": (35, 18, "left"),
        "semantic": (0, 17, "center"),
        "structure": (22, -6, "left"),
        "page": (0, 13, "center"),
        "proposition": (-5, 17, "right"),
        "topic_based": (15, -20, "left"),
        "semantic_bounded_1024_pages": (-17, -30, "right"),
        "proposition_grouped_768_pages": (18, 19, "left"),
    }
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(8.5, 4.45), layout="constrained")
        for strategy in available_strategies(summary):
            row = rows[strategy]
            recall, precision = row["page_recall"], row["page_precision"]
            dx, dy, alignment = label_positions[strategy]
            axis.scatter(recall, precision, s=54, color=COLORS["adaptive"], edgecolors="white", linewidths=0.9, zorder=3)
            axis.annotate(
                LABELS[strategy],
                (recall, precision), xytext=(dx, dy),
                textcoords="offset points", ha=alignment, va="center", fontsize=10,
                arrowprops={"arrowstyle": "-", "color": "#9A92AB", "linewidth": 0.8},
            )
        upper = max(row["page_precision"] for row in rows.values())
        axis.set_ylim(0, min(1.0, max(0.2, np.ceil((upper + 0.03) * 20) / 20)))
        axis.set_xlim(0, 1.02)
        axis.xaxis.set_major_locator(MultipleLocator(0.2))
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(color=COLORS["grid"])
        axis.set_xlabel("Полнота по страницам")
        axis.set_ylabel("Точность по страницам")
        fig.suptitle(f"QASPER · адаптивное k · {summary['corpus']['questions']} вопросов", weight="bold")
        return fig


def retrieval_metric_bars(summary: dict, heading: str, metrics: tuple[tuple[str, str, str], ...]):
    rows = rows_by_mode(summary, "adaptive")
    ordered = sorted(available_strategies(summary), key=lambda strategy: rows[strategy]["document_f1"], reverse=True)
    positions = np.arange(len(ordered))
    height = 0.74 / len(metrics)
    offsets = (np.arange(len(metrics)) - (len(metrics) - 1) / 2) * height
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(9.1, 1.6 + len(ordered) * 0.48), layout="constrained")
        for (key, label, color), offset in zip(metrics, offsets, strict=True):
            values = [rows[strategy][key] for strategy in ordered]
            bars = axis.barh(positions + offset, values, height=height * 0.86, color=color, label=label)
            axis.bar_label(bars, labels=[f"{value:.3f}".replace(".", ",") for value in values], padding=4, fontsize=9)
        axis.set_yticks(positions, [LABELS[strategy] for strategy in ordered])
        axis.invert_yaxis()
        axis.set_xlim(0, 1.12)
        axis.set_xticks(np.linspace(0, 1, 5), ["0", "0,25", "0,50", "0,75", "1"])
        axis.grid(axis="x", color=COLORS["grid"])
        axis.tick_params(axis="y", length=0)
        axis.set_xlabel(f"Среднее по {summary['corpus']['questions']} вопросам")
        axis.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=len(metrics), frameon=False)
        fig.suptitle(f"{heading} · адаптивное k", weight="bold")
        return fig


def chunk_sizes_plot(summary: dict):
    index = summary["index"]
    ordered = sorted(available_strategies(summary), key=lambda strategy: index[strategy]["median_chunk_tokens"])
    medians = [index[strategy]["median_chunk_tokens"] for strategy in ordered]
    percentiles = [index[strategy]["p90_chunk_tokens"] for strategy in ordered]
    positions = np.arange(len(ordered))
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(8.8, 1.5 + len(ordered) * 0.35), layout="constrained")
        axis.set_xscale("log")
        axis.set_xlim(min(medians) / 1.6, max(percentiles) * 1.5)
        axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.hlines(positions, medians, percentiles, color="#BDB5CC", linewidth=2)
        axis.scatter(medians, positions, color=COLORS["adaptive"], s=30, zorder=3, label="Медиана")
        axis.scatter(
            percentiles, positions, marker="D", s=65, facecolors="none", edgecolors=COLORS["strict"],
            linewidths=1.6, zorder=4, label="90-й процентиль",
        )
        axis.set_yticks(positions, [LABELS[strategy] for strategy in ordered])
        axis.invert_yaxis()
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", color=COLORS["grid"])
        axis.set_xlabel("Длина чанка в токенах · логарифмическая шкала")
        axis.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=2, frameon=False)
        fig.suptitle("Размеры чанков в тестовом корпусе QASPER", weight="bold")
        return fig


def context_plot(summary: dict, per_question: list[dict]):
    strategies = available_strategies(summary)
    tokens = [
        [int(row["context_tokens"]) for row in per_question if row["strategy"] == strategy and row["mode"] == "adaptive"]
        for strategy in strategies
    ]
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(8.8, 1.65 + len(strategies) * 0.36), layout="constrained")
        axis.boxplot(tokens, orientation="horizontal", tick_labels=[LABELS[strategy] for strategy in strategies],
                     patch_artist=True, boxprops={"facecolor": "#EFE9FA", "edgecolor": COLORS["adaptive"]},
                     medianprops={"color": COLORS["adaptive"], "linewidth": 1.8},
                     flierprops={"marker": ".", "markersize": 3, "markeredgecolor": "#796999"})
        axis.axvline(summary["budget"], color=COLORS["strict"], linewidth=1.5, linestyle="--", label="Цель 2 000")
        axis.grid(axis="x", color=COLORS["grid"])
        axis.invert_yaxis()
        axis.tick_params(axis="y", length=0)
        axis.set_xlabel(f"Длина контекста в токенах cl100k_base, {summary['corpus']['questions']} вопросов")
        axis.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), frameon=False)
        return fig


def diagnostic_plot(diagnosis: dict):
    results = diagnosis["comparisons"]
    cases = (
        ("full_index_strict", "Обычный поиск"),
        ("known_article_strict", "Поиск в указанной статье"),
        ("extractive_prompt_strict", "Инструкция копировать ответ"),
        ("oracle_pages_strict", "Эталонные страницы"),
        ("oracle_paragraphs_strict", "Опорные абзацы QASPER"),
    )
    scores = [results[name]["answer_f1"] for name, _ in cases]
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(8.5, 3.75), layout="constrained")
        positions = np.arange(len(cases))
        colors = [COLORS["adaptive"]] * 3 + [COLORS["strict"]] * 2
        axis.barh(positions, scores, height=0.56, color=colors)
        for y, score in enumerate(scores):
            axis.text(score + 0.015, y, f"{score:.3f}".replace(".", ","), va="center", fontsize=9.5)
        axis.set_yticks(positions, [label for _, label in cases])
        axis.set_xlim(0, min(1.0, max(0.6, np.ceil((max(scores) + 0.09) * 10) / 10)))
        axis.xaxis.set_major_locator(MultipleLocator(0.1))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}".replace(".", ",")))
        axis.grid(axis="x", color=COLORS["grid"])
        axis.tick_params(axis="y", length=0)
        axis.invert_yaxis()
        axis.set_xlabel(f"Средний токенный F1 ответа, {results['full_index_strict']['n']} вопросов")
        return fig


def full_test_plot(full_test: dict, scorecard: dict | None = None):
    overall = full_test["all"]
    comparisons = overall.get("vs_fixed_512", {"recursive_512": overall})
    metric = "F1 ответа"
    if scorecard and "qasper" in scorecard["tables"]:
        comparisons = {name: {"paired_delta": values["accuracy_vs_fixed_512"]["delta"],
                              "ci_95": values["accuracy_vs_fixed_512"]["ci_95"]}
                       for name, values in scorecard["tables"]["qasper"].items() if name != "fixed_512"}
        metric = "Accuracy"
    ordered = sorted(comparisons, key=lambda strategy: comparisons[strategy]["paired_delta"], reverse=True)
    sample_size = f"{overall['questions']:,}".replace(",", " ")
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(8.2, 1.8 + len(ordered) * 0.43), layout="constrained")
        for y, strategy in enumerate(ordered):
            estimate = comparisons[strategy]["paired_delta"]
            low, high = comparisons[strategy]["ci_95"]
            color = COLORS["strict"] if low > 0 else COLORS["ink"]
            axis.hlines(y, low, high, color=color, linewidth=2)
            axis.vlines([low, high], y - 0.09, y + 0.09, color=color, linewidth=1.5)
            axis.scatter(estimate, y, color=color, s=48, zorder=3)
        axis.axvline(0, color="#756E7F", linestyle="--", linewidth=1)
        axis.set_ylim(len(ordered) - 0.5, -0.5)
        axis.set_yticks(range(len(ordered)), [LABELS[strategy] for strategy in ordered])
        axis.tick_params(axis="y", length=0)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}".replace(".", ",")))
        axis.grid(axis="x", color=COLORS["grid"])
        axis.set_xlabel(f"Разница {metric} относительно Fixed 512")
        axis.set_title(f"Полный тест QASPER (n = {sample_size})", loc="left", weight="bold", pad=10)
        fig.text(0.02, 0.02, "Отрезок показывает 95%-й интервал при повторной выборке статей.",
                 fontsize=9, color=COLORS["ink"])
        fig.get_layout_engine().set(rect=(0.02, 0.085, 0.96, 0.90))
        return fig


def load_questions_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def apply_recursive_update(results: Path, summary: dict, questions: list[dict]) -> None:
    path = results / "recursive_comparisons.json"
    if not path.exists():
        return
    update = read_json(path)["qasper_short"]
    summary["index"]["recursive_512"].update(update["index"])
    for row in summary["scores"]:
        if row["strategy"] == "recursive_512":
            row.update(update["modes"][row["mode"]]["metrics"])
    questions[:] = [row for row in questions if row["strategy"] != "recursive_512"]
    for mode in ("adaptive", "strict"):
        questions.extend(dict(row, strategy="recursive_512", mode=mode)
                         for row in update["modes"][mode]["predictions"])


def apply_page_short_update(results: Path, summary: dict, questions: list[dict]) -> None:
    path = results / "page_chunking_short.json"
    if not path.exists():
        return
    update = read_json(path)
    expected_ids = {row["question_id"] for row in questions if row["strategy"] == "fixed_512"}
    for strategy, measured in update["strategies"].items():
        summary["index"][strategy] = measured["index"]
        for mode, row in measured["modes"].items():
            if {q["question_id"] for q in row["predictions"]} != expected_ids:
                raise ValueError(f"{strategy}: different short-answer selection in {mode}")
            summary["scores"].append(dict(row["metrics"], strategy=strategy, mode=mode))
            questions.extend(dict(q, strategy=strategy, mode=mode) for q in row["predictions"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot answer, retrieval and budget results")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    summary = read_json(args.results / "summary.json")
    questions = load_questions_csv(args.results / "per_question.csv")
    apply_recursive_update(args.results, summary, questions)
    apply_page_short_update(args.results, summary, questions)
    scorecard_path = args.results / "scorecard.json"
    scorecard = read_json(scorecard_path) if scorecard_path.exists() else None
    destination = args.results / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    retrieval_f1_metrics = (
        ("document_f1", "F1 по статьям", COLORS["adaptive"]),
        ("page_f1", "F1 по страницам", COLORS["strict"]),
    )
    document_metrics = (
        ("document_precision", "Точность", COLORS["adaptive"]),
        ("document_recall", "Полнота", COLORS["strict"]),
        ("document_f1", "F1", "#AB642A"),
    )
    figures = [
        ("metrics_heatmap", scorecard_heatmap(scorecard) if scorecard and "short" in scorecard["tables"]
         else metrics_heatmap(summary)),
        ("answer_f1", answer_plot(summary)), ("retrieval", retrieval_plot(summary)),
        ("granularity_radar", granularity_plot(summary)),
        ("chunk_size_distribution", chunk_sizes_plot(summary)),
        ("page_precision_recall", page_precision_recall_plot(summary)),
        ("retrieval_f1", retrieval_metric_bars(summary, "Сравнение F1 поиска", retrieval_f1_metrics)),
        ("document_level", retrieval_metric_bars(summary, "Поиск статей", document_metrics)),
        ("context_tokens", context_plot(summary, questions)),
    ]
    diagnostic_path = args.results / "answer_diagnostics.json"
    if diagnostic_path.exists():
        diagnostics = read_json(diagnostic_path)
        update = args.results / "recursive_comparisons.json"
        if update.exists():
            modes = read_json(update)["qasper_short"]["modes"]
            diagnostics["comparisons"].update({
                "full_index_strict": modes["strict"]["metrics"],
                "known_article_strict": modes["known_article_strict"]["metrics"],
                "extractive_prompt_strict": modes["extractive_prompt_strict"]["metrics"],
            })
        figures.append(("answer_diagnostics", diagnostic_plot(diagnostics)))
    full_path = args.results / "full_test.json"
    if full_path.exists():
        full = read_json(full_path)
        ablation_path = args.results / "recursive_ablation.json"
        if ablation_path.exists():
            recursive = read_json(ablation_path)["test"]["metrics"]
            full["all"]["vs_fixed_512"]["recursive_512"] = recursive["vs_fixed_512"]
        page_path = args.results / "page_chunking.json"
        if page_path.exists():
            full["all"]["vs_fixed_512"].update({name: row["metrics"]["vs_fixed_512"]
                                               for name, row in read_json(page_path)["test"].items()})
        figures.append(("full_test_comparison", full_test_plot(full, scorecard)))
    for name, figure in figures:
        figure.savefig(destination / f"{name}.png", dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    main()
