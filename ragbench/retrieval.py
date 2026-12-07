from .chunking import Chunk, token_count, token_prefix


def build_context(chunks: list[Chunk], ranked, *, k: int | None = None, budget: int | None = None) -> dict:
    if (k is None) == (budget is None):
        raise ValueError("Set either k or a token limit")
    context = ""
    blocks = []
    hits = []
    indices = ranked if k is None else ranked[:k]
    for index in indices:
        chunk = chunks[index]
        prefix = context + "\n\n" if context else ""
        candidate = prefix + chunk.text
        if budget is not None:
            candidate = token_prefix(candidate, budget)
        retained = candidate[len(prefix):]
        if not retained.strip():
            break
        hits.append({
            "chunk": int(index), "doc": chunk.doc_id, "pages": chunk.pages_in_prefix(len(retained)),
        })
        blocks.append(retained)
        context = candidate
        if len(retained) < len(chunk.text):
            break
    return {"context": context, "blocks": blocks, "hits": hits, "tokens": token_count(context)}
