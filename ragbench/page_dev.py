import argparse
import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from requests import RequestException

from .data import PDF_URL, download, read_pages
from .extension_data import CHECKSUMS
from .io import read_json, write_json

DEV_ARTICLES = 64
SAMPLE_SEED = "qasper-page-tuning-20261206"


def dev_release(data: Path) -> dict:
    file = data / "extension/raw/qasper-dev.tgz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != CHECKSUMS[file.name]:
        raise ValueError("Unexpected QASPER dev release")
    with tarfile.open(file) as archive:
        return json.load(archive.extractfile("qasper-dev-v0.3.json"))


def fetch_paper(entry, *, target: Path):
    identifier, title = entry
    pdf = target / "pdf" / f"{identifier}.pdf"
    try:
        checksum = download(pdf, PDF_URL.format(identifier))
        return (identifier, title, pdf, checksum), None
    except (RequestException, OSError, ValueError) as error:
        return None, {"id": identifier, "error": str(error)}


def parse_paper(fetched, target: Path) -> dict:
    identifier, title, pdf, checksum = fetched
    pages_file = target / "pages" / f"{identifier}.{checksum[:16]}.json"
    if pages_file.exists():
        return read_json(pages_file)
    pages = read_pages(pdf)
    if not any(page.strip() for page in pages):
        raise ValueError("No extractable text")
    document = {"id": identifier, "title": title, "pages": pages, "pdf_sha256": checksum}
    write_json(pages_file, document, compact=True)
    return document


def prepare(data: Path, cache: Path) -> tuple[list[dict], dict]:
    path = cache / "documents.json"
    all_papers = dev_release(data)
    if path.exists():
        docs = read_json(path)["documents"]
        return docs, {doc["id"]: all_papers[doc["id"]] for doc in docs}
    ids = sorted(all_papers, key=lambda identifier:
                 hashlib.sha256(f"{SAMPLE_SEED}:{identifier}".encode()).digest())[:DEV_ARTICLES]
    entries = [(i, all_papers[i]["title"]) for i in ids]
    documents, failures = [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for fetched, error in pool.map(partial(fetch_paper, target=cache), entries):
            if fetched is not None:
                try:
                    documents.append(parse_paper(fetched, cache))
                except (OSError, RuntimeError, ValueError) as parse_error:
                    error = {"id": fetched[0], "error": str(parse_error)}
            if error is not None:
                failures.append(error)
                print(f"Dev PDF {error['id']} failed", flush=True)
            elif len(documents) % 8 == 0:
                print(f"Prepared {len(documents)} dev PDFs", flush=True)
    if len(documents) < 40:
        raise ValueError(f"Only {len(documents)} of {DEV_ARTICLES} dev PDFs were readable")
    write_json(path, {"requested": ids, "documents": documents, "failures": failures}, compact=True)
    return documents, {doc["id"]: all_papers[doc["id"]] for doc in documents}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/chunking-page-dev"))
    args = parser.parse_args()
    documents, _ = prepare(args.data, args.cache)
    print(f"Ready: {len(documents)} development articles")


if __name__ == "__main__":
    main()
