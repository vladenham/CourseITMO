import argparse
import hashlib
import json
import re
import tarfile
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import pymupdf
import pymupdf4llm
import requests
import tiktoken
from rapidfuzz import fuzz
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .io import read_json, write_json

SEED = 20261204
ARCHIVE = "qasper-test-and-evaluator-v0.3.tgz"
ARCHIVE_URL = f"https://qasper-dataset.s3.us-west-2.amazonaws.com/{ARCHIVE}"
ARCHIVE_SHA256 = "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72"
PDF_URL = "https://arxiv.org/pdf/{}"
PLACEHOLDER = re.compile(r"\b(?:BIBREF|FIGREF|TABREF|SECREF|INLINEFORM|DISPLAYFORM)\d+\b", re.I)


def download(path: Path, url: str, expected_hash: str | None = None) -> str:
    if not path.exists():
        with requests.Session() as session:
            retry = Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
            session.mount("https://", HTTPAdapter(max_retries=retry))
            response = session.get(url, timeout=(10, 60))
            response.raise_for_status()
        content = response.content
        if path.suffix == ".pdf" and not content.startswith(b"%PDF-"):
            raise ValueError(f"Expected a PDF at {url}")
        actual_hash = hashlib.sha256(content).hexdigest()
        if expected_hash is not None and actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch at {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(content)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return actual_hash
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_hash is not None and actual_hash != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return actual_hash


def qasper_test(raw: Path) -> dict:
    archive_path = raw / ARCHIVE
    download(archive_path, ARCHIVE_URL, ARCHIVE_SHA256)
    with tarfile.open(archive_path) as archive:
        return json.load(archive.extractfile("qasper-test-v0.3.json"))


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\[([^\]\n]+)\]\(https?://[^\s)]+\)", r"\1", text)
    text = re.sub(r"</?(?:sup|sub)>", "", text)
    text = re.sub(r"(\*\*\*|\*\*|`)([^\n]+?)\1", r"\2", text)
    text = re.sub(r"(?<!\w)_([^\n_]+)_(?!\w)", r"\1", text)
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)
    lines = [line.strip() for line in text.splitlines()]
    lines = [line if line not in {"---", "-----", "***"} else "" for line in lines]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def read_pages(path: Path) -> list[str]:
    with pymupdf.open(path) as pdf:
        pages = pymupdf4llm.to_markdown(
            pdf, page_chunks=True, use_ocr=False, ignore_images=True,
            ignore_graphics=True, show_progress=False,
        )
        if len(pages) != len(pdf):
            raise ValueError(f"Page count mismatch for {path.name}")
    return [clean(page["text"]) for page in pages]


def lexical_tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def fingerprint(text: str) -> str:
    return "".join(lexical_tokens(text))


def contains_words(sequence: list[str], phrase: list[str]) -> bool:
    return bool(phrase) and any(
        sequence[i:i + len(phrase)] == phrase
        for i in range(len(sequence) - len(phrase) + 1)
    )


def evidence_location(evidence: str, normalized_pages: list[str]) -> tuple[tuple[int, ...], float]:
    if evidence.startswith("FLOAT SELECTED:"):
        return (), 0.0
    needle = fingerprint(PLACEHOLDER.sub("", evidence))
    if len(needle) < 40:
        return (), 0.0
    matches = [(index,) for index, page in enumerate(normalized_pages, 1) if needle in page]
    if not matches:
        for index, (left, right) in enumerate(zip(normalized_pages, normalized_pages[1:]), 1):
            if left and right and needle in left[-len(needle):] + right[:len(needle)]:
                matches.append((index, index + 1))
    if matches:
        return (matches[0], 100.0) if len(matches) == 1 else ((), 0.0)
    ranked = sorted(
        ((fuzz.partial_ratio(needle, text), page) for page, text in enumerate(normalized_pages, 1) if text),
        reverse=True,
    )
    if not ranked:
        return (), 0.0
    score, page = ranked[0]
    runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
    return ((page,), round(score, 2)) if score >= 90 and score - runner_up >= 6 else ((), 0.0)


def select_questions(doc_id: str, paper: dict, pages: list[str], audit: Counter) -> list[dict]:
    normalized_pages = [fingerprint(page) for page in pages]
    page_words = [lexical_tokens(page) for page in pages]
    selected = []
    seen = set()
    for query in sorted(paper["qas"], key=lambda row: row["question_id"]):
        audit["candidate_questions"] += 1
        question = query["question"].strip()
        normalized_question = fingerprint(question)
        if not normalized_question:
            audit["empty_question"] += 1
            continue
        annotations = []
        has_extractive = False
        for record in query["answers"]:
            answer = record["answer"]
            spans = answer["extractive_spans"]
            if answer["unanswerable"] or len(spans) != 1 or not answer["evidence"]:
                continue
            reference = re.sub(r"\s+", " ", PLACEHOLDER.sub("", spans[0])).strip(" ,.;")
            reference_words = lexical_tokens(reference)
            if not 1 <= len(reference_words) <= 25:
                continue
            has_extractive = True
            passages = answer["evidence"]
            if not any(contains_words(lexical_tokens(passage), reference_words) for passage in passages):
                continue
            located = [evidence_location(passage, normalized_pages) for passage in passages]
            if all(location for location, _ in located):
                reference_pages = sorted({page for location, _ in located for page in location})
                if not any(contains_words(page_words[page - 1], reference_words) for page in reference_pages):
                    continue
                annotations.append({
                    "id": record["annotation_id"],
                    "answer": reference,
                    "pages": reference_pages,
                    "alignment_scores": [score for _, score in located],
                })
        if not annotations:
            audit["unaligned_evidence" if has_extractive else "no_short_extractive_reference"] += 1
            continue
        if normalized_question in seen:
            audit["duplicate_question"] += 1
            continue
        seen.add(normalized_question)
        selected.append({
            "id": query["question_id"], "doc_id": doc_id, "title": paper["title"],
            "question": question, "annotations": annotations,
            "answers": sorted({a["answer"] for a in annotations}),
            "pages": sorted({page for a in annotations for page in a["pages"]}),
        })
        audit["accepted_questions"] += 1
    return selected


def parse_pdf(raw: Path, doc_id: str, expected: dict) -> tuple[dict, list[str]]:
    path = raw / f"{doc_id}.pdf"
    canonical = PDF_URL.format(doc_id)
    archived = f"{canonical}v1"
    archive_path = raw / f"{doc_id}.v1.pdf"
    url = expected.get("url", archived if archive_path.exists() and not path.exists() else canonical)
    if url == archived:
        path = archive_path
    try:
        checksum = download(path, url, expected.get("sha256"))
    except requests.HTTPError as error:
        if expected or url != canonical or error.response.status_code != 404:
            raise
        url, path = archived, archive_path
        checksum = download(path, url)
    cache = raw / f"{doc_id}.{checksum[:12]}.pages.json"
    if cache.exists():
        pages = read_json(cache)
    else:
        pages = read_pages(path)
        write_json(cache, pages, compact=True)
    if not any(fingerprint(page) for page in pages):
        raise ValueError(f"No accessible text in {doc_id}")
    return {"id": doc_id, "url": url, "sha256": checksum}, pages


def prepare(root: Path, count: int | None, workers: int, lock: Path) -> None:
    raw = root / "raw"
    papers = qasper_test(raw)
    locked = read_json(lock) if lock.exists() else None
    pinned = {entry["id"]: entry for entry in locked["papers"]} if locked else {}
    if locked and count is not None and count > len(pinned):
        raise ValueError(f"Manifest has only {len(pinned)} papers")
    identifiers = list(pinned) if locked else sorted(
        papers, key=lambda doc_id: hashlib.sha256(f"{SEED}:{doc_id}".encode()).digest(),
    )
    target = len(identifiers) if count is None else count
    exhaustive = locked is None and count is None
    encoding = tiktoken.get_encoding("cl100k_base")

    documents, manifest, questions, skipped = [], [], [], []
    titles = set()
    audit = Counter()
    attempted = 0
    batch_size = len(identifiers) if count is None else workers
    # Each worker owns its PyMuPDF document and never shares it with another process.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(identifiers), batch_size):
            candidates = identifiers[offset:offset + batch_size]
            if locked:
                candidates = candidates[:target - len(documents)]
            futures = {doc_id: pool.submit(parse_pdf, raw, doc_id, pinned.get(doc_id, {})) for doc_id in candidates}
            for doc_id, future in futures.items():
                if len(documents) == target:
                    break
                attempted += 1
                try:
                    info, pages = future.result()
                except (requests.RequestException, OSError, ValueError, RuntimeError) as error:
                    if locked:
                        raise RuntimeError(f"Pinned paper {doc_id} is unavailable") from error
                    skipped.append({"id": doc_id, "reason": str(error)})
                    print(f"Skipped {doc_id}: {error}", flush=True)
                    continue
                paper = papers[doc_id]
                title = fingerprint(paper["title"])
                if title in titles:
                    skipped.append({"id": doc_id, "reason": "duplicate title"})
                    continue
                titles.add(title)
                selected = select_questions(doc_id, paper, pages, audit)
                questions.extend(selected)
                documents.append({"id": doc_id, "title": paper["title"], "pages": pages})
                manifest.append({
                    **info, "title": paper["title"], "pdf_pages": len(pages),
                    "text_pages": sum(bool(fingerprint(page)) for page in pages),
                    "document_tokens": len(encoding.encode_ordinary("\n\n".join(p for p in pages if fingerprint(p)))),
                    "questions": len(selected),
                })
                print(f"{attempted:3}/{len(identifiers)} {doc_id}: {len(pages)} pages, {len(selected)} questions", flush=True)
            if len(documents) == target:
                break

    if (len(documents) != target and not exhaustive) or not questions:
        raise ValueError(f"Prepared {len(documents)} of {target} papers and {len(questions)} questions")
    if len({question["id"] for question in questions}) != len(questions):
        raise ValueError("Duplicate question IDs")
    info = {
        "dataset": "QASPER test v0.3", "license": "CC BY 4.0",
        "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256, "seed": SEED,
        "source_test_documents": len(papers),
        "source_test_questions": sum(len(paper["qas"]) for paper in papers.values()),
        "papers": manifest, "question_filter": dict(sorted(audit.items())),
        "skipped_documents_during_selection": locked["skipped_documents_during_selection"] if locked else skipped,
    }
    write_json(root / "prepared" / "documents.json", documents, compact=True)
    write_json(root / "prepared" / "questions.json", questions)
    write_json(root / "prepared" / "audit.json", info)
    if locked is None:
        write_json(lock, info)
    print(f"Prepared {len(documents)} papers and {len(questions)} questions", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--count", type=int, help="Limit the run to this many papers. Default: all test papers or the pinned manifest.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (args.count is not None and args.count < 1) or args.workers < 1:
        parser.error("--count and --workers must be positive")
    prepare(args.data, args.count, args.workers, args.manifest)


if __name__ == "__main__":
    main()
