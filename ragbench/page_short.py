import argparse
import hashlib
import shutil
from pathlib import Path
from statistics import mean

import torch

from .chunking import SourceDocument
from .data import SEED
from .experiment import MODES, query_text, run_generation, run_retrieval
from .full_test import run_metadata
from .io import read_json, write_json
from .metrics import METRICS, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/chunking-page-benchmark"))
    args = parser.parse_args()
    data = Path("data/prepared")
    full_path = Path("results/page_chunking.json")
    full = read_json(full_path)
    document_path = data / "documents.json"
    question_path = data / "questions.json"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if (hashlib.sha256(document_path.read_bytes()).hexdigest() != full["documents_sha256"]
            or any(full[key] != value for key, value in run_metadata(device).items())):
        raise ValueError("The complete run used different documents or model settings")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.74)
    torch.manual_seed(SEED)
    signature = hashlib.sha256(full_path.read_bytes() + question_path.read_bytes() + Path(__file__).read_bytes())
    work = args.cache / "short" / signature.hexdigest()[:20]
    work.mkdir(parents=True, exist_ok=True)
    strategies = tuple(full["dev"]["selected"])
    known = full["predictions"]
    queries = read_json(question_path)
    if not {q["id"] for q in queries} <= known.keys():
        raise ValueError("The short questions are outside the official test")
    for strategy in strategies:
        filename = f"{strategy}.chunks.json"
        target = work / filename
        if not target.exists():
            candidates = list(args.cache.glob(f"*/test/{filename}"))
            if len(candidates) != 1:
                raise ValueError(f"Expected a unique complete cached index for {strategy}")
            shutil.copyfile(candidates[0], target)
    docs = [SourceDocument.from_record(record) for record in read_json(document_path)]
    texts = [query_text(q) for q in queries]
    retrieval = run_retrieval(docs, texts, work, device, strategies)
    answers = run_generation(texts, retrieval, work, device, strategies)
    result = {}
    for strategy in strategies:
        modes = {}
        for mode in MODES:
            predictions = [{"question_id": q["id"], **evaluate(q, context, answer)}
                           for q, context, answer in zip(queries, retrieval[strategy][mode],
                                                         answers[strategy, mode], strict=True)]
            metrics = {key: mean(row[key] for row in predictions) for key in METRICS}
            modes[mode] = {"metrics": metrics, "predictions": predictions}
        result[strategy] = {"index": retrieval[strategy]["index"], "modes": modes}
    write_json(Path("results/page_chunking_short.json"), {"questions": len(queries), "strategies": result}, compact=True)


if __name__ == "__main__":
    main()
