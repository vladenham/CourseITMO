import argparse
import csv
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from .chunking import token_count
from .data import download
from .io import read_json, write_json

REVISION = "47132eb5367cfdcba0a3b33a0b3ffc81185bd7e8"
SOURCES = {
    "cuad.zip": "https://raw.githubusercontent.com/The-Atticus-Project/cuad/master/data.zip",
    "doc2dial.zip": "https://doc2dial.github.io/file/doc2dial_v1.0.1.zip",
    "qasper-dev.tgz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "kubernetes.tgz": f"https://codeload.github.com/kubernetes/website/tar.gz/{REVISION}",
    "sample_utterances.csv": "https://data.mendeley.com/public-files/datasets/btm76zndnt/files/4e1eec04-5c2f-44f5-a855-690519f57f4d/file_downloaded",
    "issues.csv": "https://data.mendeley.com/public-files/datasets/btm76zndnt/files/2018b884-181a-482b-8a06-a86bbf41f4e7/file_downloaded",
}
CHECKSUMS = {
    "cuad.zip": "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a",
    "doc2dial.zip": "94499fa5259f69018d2458cb948552e7a05f424711a95a562bb9e816a515dc23",
    "qasper-dev.tgz": "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a",
    "kubernetes.tgz": "a8b80814c364ff80a0e83dc9eab3a38e00467bb83e002ab1a7e81c69e0dff5bc",
    "sample_utterances.csv": "6486067634164a8d9fc361887b9b700965e704c9b03c87ef4e19275cccf30196",
    "issues.csv": "eab3b8857bc19bd917e0767fb9c30b7714d5468b25c5a1c1cd71a760e9602f02",
}
TECHQA_REVISION = "0b5bbc84b7f07d6d09d063130e90b716d8d4a32a"
MSQA_REVISION = "4be7e0376f3fa2ee8cbaa90644bd0eeb291c43f4"
TECHQA_URL = f"https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/resolve/{TECHQA_REVISION}"
MSQA_URL = f"https://raw.githubusercontent.com/microsoft/Microsoft-Q-A-MSQA-/{MSQA_REVISION}/data"
LABELED_DOWNLOADS = {
    "techqa.json": (f"{TECHQA_URL}/train.json", "69d97231509482ed6bd5ec1c4bc0607acb82a88d11169eb8383592d0ca8b93c7"),
    "techqa-corpus.zip": (f"{TECHQA_URL}/corpus.zip", "c06aa287dcc1abf8db6b49b8495df095db73342d729f6451ac330785245d10be"),
    "msqa.csv": (f"{MSQA_URL}/msqa-32k.csv", "ad8c9b0812c901d0a041ccce618dc4f0066b7f59eda649303bcfebe28aac7fe0"),
    "msqa-test.txt": (f"{MSQA_URL}/test_id.txt", "913ad5e938878a530be34f9b3f7816b1ff97a1f3e6906fce663fa40167abc7e8"),
}
DOMAINS = ("contracts", "docs", "support", "services")
PROVENANCE = {
    "contracts": ["The Atticus Project", "CUAD v1", "CC BY 4.0", "https://www.atticusprojectai.org/cuad/"],
    "docs": ["The Kubernetes Authors", f"1.34 / {REVISION}", "CC BY 4.0", "https://github.com/kubernetes/website"],
    "support": ["Mohammad Abdellatif", "Help Desk Tickets v3", "CC BY 4.0", "https://doi.org/10.17632/btm76zndnt.3"],
    "services": ["IBM Research", "Doc2Dial 1.0.1", "CC BY 3.0", "https://doc2dial.github.io/data.html"],
    "papers": ["Dasigi et al.", "QASPER dev v0.3", "CC BY 4.0", "https://aclanthology.org/2021.naacl-main.365/"],
}
LABELED_PROVENANCE = {
    "docs": ["IBM Research / NVIDIA", f"TechQA-RAG-Eval / {TECHQA_REVISION}", "Apache-2.0",
             "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval"],
    "support": ["Microsoft", f"Microsoft Q&A / {MSQA_REVISION}", "CDLA-Permissive-2.0",
                "https://github.com/microsoft/Microsoft-Q-A-MSQA-"],
}


def digest(value: str, salt: str = "ragbench-extension-1") -> str:
    return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()


def document(domain, split, identifier, group, title, source, text, boundaries=(), date=None):
    return {"id": f"{domain}:{identifier}", "group": f"{domain}:{group}", "title": title,
            "source": source, "text": text, "boundaries": sorted(set(boundaries)),
            "split": split, "domain": domain, "available_from": date}


def question(doc, identifier, prompt, references, evidence, origin, *, absent=False, extra=None):
    return {"id": f"{doc['domain']}:{identifier}", "doc_id": doc["id"], "group": doc["group"],
            "query": prompt, "answers": references, "evidence": evidence, "unanswerable": absent,
            "origin": origin, "domain": doc["domain"], "split": doc["split"], **(extra or {})}


def contract_family(title):
    return re.sub(r"[^a-z0-9]", "", re.split(r"[_-](?:20|19)?\d", title, maxsplit=1)[0].lower())


def contracts(raw, audit):
    with ZipFile(raw / "cuad.zip") as archive:
        rows = json.loads(archive.read("CUADv1.json"))["data"]
        test = {row["title"] for row in json.loads(archive.read("test.json"))["data"]}
    test_groups = {contract_family(title) for title in test}
    test_texts = {digest(row["paragraphs"][0]["context"]) for row in rows if row["title"] in test}
    docs, questions = [], []
    for row in rows:
        title = row["title"]
        (part,) = row["paragraphs"]
        source = part["context"]
        group = contract_family(title)
        if title not in test and (group in test_groups or digest(source) in test_texts):
            audit["contracts:cross_split_family_or_exact_copy"] += 1
            continue
        split = "test" if title in test else "dev"
        cuts = [m.start() for m in re.finditer(r"(?m)^[ \t]*(?:ARTICLE\s+[IVX\d]+|SECTION\s+\d+|\d+\.[ \t]+[A-Z])", source)]
        doc = document("contracts", split, title, group, title, PROVENANCE["contracts"][3], source, cuts)
        docs.append(doc)
        for item in part["qas"]:
            spans, refs = [], []
            for answer in item["answers"]:
                left, text = answer["answer_start"], answer["text"]
                if text.strip() and source[left:left + len(text)] == text:
                    spans.append([doc["id"], left, left + len(text)])
                    refs.append(text)
            if not spans and not item["is_impossible"]:
                audit["contracts:unaligned"] += 1
                continue
            kind = item["id"].rsplit("__", 1)[-1]
            prompt = (f"Contract: {title}\nFind the clause or clauses for {kind}. "
                      + item["question"].partition("Details:")[2].strip())
            questions.append(question(doc, item["id"], prompt, refs, [spans] if spans else [],
                                      "CUAD annotated clauses", absent=item["is_impossible"],
                                      extra={"category": kind}))
    return docs, questions


def government(raw, audit):
    with ZipFile(raw / "doc2dial.zip") as archive:
        sources = json.loads(archive.read("doc2dial_doc.json"))["doc_data"]
        splits = {name: json.loads(archive.read(f"doc2dial_dial_{name}.json"))["dial_data"]
                  for name in ("validation", "test")}
    docs, questions = [], []
    for area, records in sources.items():
        for key, row in records.items():
            text = row["doc_text"]
            if not text.strip():
                continue
            # The official dialogue splits share source documents.
            group = digest(" ".join(text.lower().split()), "doc2dial-content")
            split = "dev" if int(digest(group), 16) % 4 == 0 else "test"
            headings = [int(s["start_sp"]) for s in row["spans"].values() if s["tag"] in {"h1", "h2", "h3"}]
            doc = document("services", split, key, group, row["title"], key, text, headings)
            docs.append(doc)
            dialogs = splits["validation" if split == "dev" else "test"][area].get(key, [])
            for dialog in dialogs:
                turns = dialog["turns"]
                for i, (user, agent) in enumerate(zip(turns, turns[1:])):
                    if user["role"] != "user" or agent["role"] != "agent" or "solution" not in agent["da"]:
                        continue
                    if "query" not in user["da"] or not agent["utterance"].strip():
                        continue
                    spans = []
                    for ref in agent["references"]:
                        span = row["spans"].get(str(ref["sp_id"]))
                        if span:
                            start, stop = int(span["start_sp"]), int(span["end_sp"])
                            if text[start:stop] == span["text_sp"] and text[start:stop].strip():
                                spans.append([doc["id"], start, stop])
                    if not spans or len(spans) != len(agent["references"]):
                        audit["services:unaligned"] += 1
                        continue
                    previous = [f"{turn['role']}: {turn['utterance']}" for turn in turns[max(0, i - 2):i]]
                    prompt = "\n".join([f"Service: {area}", *previous, f"Question: {user['utterance']}"])
                    identifier = f"{dialog['dial_id']}:{agent['turn_id']}"
                    questions.append(question(doc, identifier, prompt, [agent["utterance"]], [spans],
                                              "Doc2Dial annotated dialogue"))
    return docs, questions


def guides(raw, audit):
    docs = []
    with tarfile.open(raw / "kubernetes.tgz", "r|gz") as archive:
        for item in archive:
            parts = item.name.split("/")
            if (not item.isfile() or parts[1:4] != ["content", "en", "docs"]
                    or len(parts) < 6 or parts[4] not in {"tasks", "concepts"} or not item.name.endswith(".md")):
                continue
            if parts[0] != f"website-{REVISION}":
                raise ValueError("Unexpected Kubernetes snapshot")
            path = "/".join(parts[4:])
            if re.search(r"(?:^|/)_(?:index|print)\.md$", path):
                continue
            source = archive.extractfile(item).read().decode("utf-8").replace("\r\n", "\n")
            front = re.match(r"\A---\n(.*?)\n---\s*\n", source, re.S)
            if front:
                header = re.search(r"(?m)^title:\s*([^\n]+)", front[1])
                title = header[1].strip("\"' ") if header else item.name.rsplit("/", 1)[-1][:-3]
                source = source[front.end():]
            else:
                title = item.name.rsplit("/", 1)[-1][:-3]
            cuts = [m.start() for m in re.finditer(r"(?m)^#{1,4} +", source)]
            group = "/".join(parts[4:6]) if len(parts) > 6 else path
            split = "dev" if int(digest(group), 16) % 4 == 0 else "test"
            if source.strip():
                docs.append(document("docs", split, path, group, title,
                                     f"https://github.com/kubernetes/website/blob/{REVISION}/content/en/docs/{path}",
                                     source, cuts))
    return docs


PRIVATE_TEXT = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|https?://[^\s<>]+")


def tickets(raw, audit):
    by_ticket = defaultdict(list)
    with (raw / "sample_utterances.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["is_private"] != "0.0" or not row["actionbody"].strip():
                audit["support:private_or_empty_utterance"] += 1
                continue
            by_ticket[row["issueid"].removesuffix(".0")].append(row)
    metadata = {}
    with (raw / "issues.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = row["id"].removesuffix(".0")
            if key in by_ticket:
                metadata[key] = row
    docs = []
    for key, rows in sorted(by_ticket.items()):
        meta = metadata.get(key, {})
        if (meta.get("issue_status", "").lower() not in {"closed", "resolved", "done"}
                or not meta.get("issue_resolution_date")):
            audit["support:missing_closure"] += 1
            continue
        rows.sort(key=lambda row: (int(row["comment_seq"]), int(row["utr_seq"])))
        blocks, starts, original = [], [], []
        size = 0
        for row in rows:
            body = PRIVATE_TEXT.sub("[redacted]", row["actionbody"]).strip()
            if not body:
                continue
            block = f"{row['author_role']}: {body}"
            starts.append(size)
            size += len(block) + 2
            blocks.append(block)
            if row["author_role"] == "reporter":
                original.append(body)
        if not original or not blocks:
            audit["support:missing_reporter"] += 1
            continue
        normalized = " ".join(re.sub(r"\bph_\w+", "", part.lower()) for part in original)
        group = digest(" ".join(re.findall(r"\w+", normalized)))[:20]
        split = "dev" if int(digest(group), 16) % 4 == 0 else "test"
        doc = document("support", split, key, group, "Support case", PROVENANCE["support"][3],
                       "\n\n".join(blocks), starts, meta["issue_resolution_date"])
        doc["symptom"] = original[0]
        doc["opened"] = meta.get("issue_created")
        docs.append(doc)
    return docs


def papers(raw, audit):
    with tarfile.open(raw / "qasper-dev.tgz") as archive:
        rows = json.load(archive.extractfile("qasper-dev-v0.3.json"))
    docs, questions = [], []
    for key, row in rows.items():
        blocks, starts, positions = [], [], {}
        size = 0
        for part in [{"section_name": "Abstract", "paragraphs": [row["abstract"]]}, *row["full_text"]]:
            heading = "# " + (part["section_name"] or "Section")
            starts.append(size)
            blocks.append(heading)
            size += len(heading) + 2
            for passage in part["paragraphs"]:
                positions.setdefault(passage, (size, size + len(passage)))
                blocks.append(passage)
                size += len(passage) + 2
        doc = document("papers", "dev", key, key, row["title"], f"https://arxiv.org/abs/{key}",
                       "\n\n".join(blocks), starts)
        docs.append(doc)
        for q in row["qas"]:
            groups, refs = [], []
            for ann in q["answers"]:
                answer = ann["answer"]
                if not answer["unanswerable"]:
                    reference = answer["free_form_answer"] or ", ".join(answer["extractive_spans"])
                    if not reference and answer["yes_no"] is not None:
                        reference = "Yes" if answer["yes_no"] else "No"
                    if reference:
                        refs.append(reference)
                spans = answer["evidence"]
                if not answer["unanswerable"] and spans and all(p in positions for p in spans):
                    groups.append([[doc["id"], *positions[p]] for p in spans])
            if groups and refs:
                questions.append(question(doc, q["question_id"], f"Article: {row['title']}\n{q['question']}",
                                          refs, groups, "QASPER dev human annotation"))
    return docs, questions


def annotated_questions(docs, path):
    if not path.exists():
        return []
    rows = []
    for record in read_json(path):
        doc = docs[record["doc_id"]]
        text = doc["text"]
        spans = []
        for snippet in record["quotes"]:
            start = text.find(snippet)
            if start < 0 or text.find(snippet, start + 1) >= 0:
                raise ValueError(f"{record['id']}: quote must match its source exactly once")
            spans.append([doc["id"], start, start + len(snippet)])
        rows.append(question(doc, record["id"], record["query"], record["answers"], [spans] if spans else [],
                             record["origin"], absent=record.get("unanswerable", False),
                             extra={"category": record.get("category", "fact")}))
    return rows


def normalized(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def answer_span(text, answer):
    matches = list(re.finditer(r"\w+", text))
    words = [match[0].casefold() for match in matches]
    target = normalized(answer).split()
    if not target:
        return None
    for i, word in enumerate(words):
        if word == target[0] and words[i:i + len(target)] == target:
            return matches[i].start(), matches[i + len(target) - 1].end()
    return None


def techqa(raw, audit):
    records = read_json(raw / "techqa.json")
    docs, groups = {}, {}
    with ZipFile(raw / "techqa-corpus.zip") as archive:
        for item in archive.infolist():
            if item.is_dir() or not item.filename.endswith(".txt"):
                continue
            text = archive.read(item).decode("utf-8-sig", errors="replace").strip()
            if not text:
                continue
            key = Path(item.filename).name
            groups[key] = digest(" ".join(text.casefold().split()), "techqa-source")
            docs[key] = text
    test_groups = {groups[c["filename"]] for row in records if row["id"].startswith("DEV_")
                   for c in row["contexts"]}
    dev_groups = {groups[c["filename"]] for row in records if row["id"].startswith("TRAIN_")
                  for c in row["contexts"]}
    output = {}
    for key, text in docs.items():
        group = groups[key]
        split = "test" if group in test_groups else ("dev" if group in dev_groups or int(group, 16) % 4 == 0 else "test")
        title = text.split("\n", 1)[0].removeprefix("Title: ")
        cuts = [m.start() for m in re.finditer(r"(?m)^[ \t]*(?:ABSTRACT|SYMPTOM|CAUSE|RESOLUTION|DIAGNOSING|ENVIRONMENT)\s*$", text)]
        output[key] = document("docs", split, key, group, title, LABELED_PROVENANCE["docs"][3], text, cuts)
    queries = []
    for row in records:
        identifier = row["id"]
        split = "test" if identifier.startswith("DEV_") else "dev"
        origin = "TechQA-RAG-Eval"
        if row["is_impossible"]:
            placeholder = document("docs", split, identifier, identifier, "", "", "")
            queries.append(question(placeholder, identifier, row["question"].strip(), [], [], origin, absent=True))
            continue
        doc, = [output[c["filename"]] for c in row["contexts"]]
        if doc["split"] != split:
            audit["techqa:train_question_on_test_document"] += 1
            continue
        span = answer_span(doc["text"], row["answer"])
        if span is None:
            audit["techqa:answer_without_exact_span"] += 1
            continue
        queries.append(question(doc, identifier, row["question"].strip(), [row["answer"]],
                                [[[doc["id"], *span]]], origin))
    return list(output.values()), queries


def msqa(raw, audit):
    heldout = set((raw / "msqa-test.txt").read_text(encoding="utf-8-sig").split())
    csv.field_size_limit(2**30)
    with (raw / "msqa.csv").open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    test_questions, test_answers = set(), set()
    for row in records:
        if row["Split"] == "test":
            test_questions.add(digest(normalized(row["QuestionText"])))
            test_answers.add(digest(normalized(row["ProcessedAnswerText"])))
    docs, questions = [], []
    for row in records:
        identifier = row["QuestionId"]
        query = row["QuestionText"].strip()
        answer = row["ProcessedAnswerText"].strip().replace("\r\n", "\n")
        if not query or not answer:
            audit["msqa:empty_question_or_answer"] += 1
            continue
        group = digest(normalized(answer))
        split = "test" if row["Split"] == "test" else "dev"
        if split == "dev" and (digest(normalized(query)) in test_questions or group in test_answers):
            audit["msqa:dev_duplicate_in_test"] += 1
            continue
        cuts = [m.start() for m in re.finditer(r"(?m)^#{1,4} +", answer)]
        doc = document("support", split, identifier, group, "Accepted support reply", row["Url"], answer, cuts)
        docs.append(doc)
        if split == "dev" or identifier in heldout:
            questions.append(question(doc, identifier, query, [answer], [[[doc["id"], 0, len(answer)]]],
                                      "Microsoft Q&A accepted answer"))
    return docs, questions


def prepare(root, annotation, profile="pilot", shared_raw=None):
    raw = root / "raw"
    shared = shared_raw or raw
    downloads = dict(SOURCES)
    if profile == "labeled":
        downloads = {name: SOURCES[name] for name in ("cuad.zip", "doc2dial.zip", "qasper-dev.tgz")}
    hashes = {name: {"sha256": download(shared / name, url, CHECKSUMS[name]), "url": url}
              for name, url in downloads.items()}
    if profile == "labeled":
        hashes.update({name: {"sha256": download(raw / name, url, checksum), "url": url}
                       for name, (url, checksum) in LABELED_DOWNLOADS.items()})
    audit = Counter()
    docs, annotations = {}, []
    for reader in (contracts, government, papers):
        collected, questions = reader(shared, audit)
        docs.update((doc["id"], doc) for doc in collected)
        annotations.extend(questions)
    if profile == "labeled":
        for reader in (techqa, msqa):
            collected, questions = reader(raw, audit)
            docs.update((doc["id"], doc) for doc in collected)
            annotations.extend(questions)
    else:
        for reader in (guides, tickets):
            docs.update((doc["id"], doc) for doc in reader(shared, audit))
        annotations.extend(annotated_questions(docs, annotation))
    if len({q["id"] for q in annotations}) != len(annotations):
        raise ValueError("Duplicate question IDs")
    overview = {}
    for domain in (*DOMAINS, "papers"):
        overview[domain] = {}
        for split in ("dev", "test"):
            subset = [doc for doc in docs.values() if (doc["domain"], doc["split"]) == (domain, split)]
            qs = [q for q in annotations if (q["domain"], q["split"]) == (domain, split)]
            overview[domain][split] = {
                "documents": len(subset), "groups": len({doc["group"] for doc in subset}),
                "questions_available": len(qs), "question_groups": len({q["group"] for q in qs}),
                "unanswerable": sum(q["unanswerable"] for q in qs),
                "short_documents_up_to_512": sum(token_count(doc["text"]) <= 512 for doc in subset),
            }
    manifest = {"profile": profile, "sources": hashes, "attribution": (
        PROVENANCE | LABELED_PROVENANCE if profile == "labeled" else PROVENANCE),
        "counts": overview, "exclusions": dict(audit)}
    write_json(root / "documents.json", docs, compact=True)
    write_json(root / "questions.json", annotations, compact=True)
    write_json(root / "manifest.json", manifest)
    print(json.dumps(manifest["counts"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--annotations", type=Path, default=Path("docs/extension/annotations.json"))
    parser.add_argument("--profile", choices=("pilot", "labeled"), default="pilot")
    parser.add_argument("--shared-raw", type=Path, default=Path("data/extension/raw"))
    args = parser.parse_args()
    root = args.root or Path("data/extension" if args.profile == "pilot" else "data/extension/labeled")
    prepare(root, args.annotations, args.profile, args.shared_raw if args.profile == "labeled" else None)


if __name__ == "__main__":
    main()
