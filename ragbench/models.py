import json
from collections.abc import Callable, Iterator, Sequence, Sized
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from . import fast_propositions
from .chunking import Chunk, PropositionInput, sentence_spans
from .io import read_json, write_json
from .t5_cuda import greedy_decode

MODEL_SPECS = {
    "embedding": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"),
    "proposition": ("chentong00/propositionizer-wiki-flan-t5-large", "aaa3ddeef7ac710cdbfa3ae306fa2c6fec21884a"),
    "answer": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
ABSTAIN = "UNKNOWN"


def load_model(role: str, model_class, device: str, **kwargs):
    name, revision = MODEL_SPECS[role]
    print(f"Loading {name} on {device}", flush=True)
    options = {"revision": revision, "token": False, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(name, **options)
    dtype = torch.float32
    if device == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif device == "cuda" and role != "proposition":
        dtype = torch.float16
    model = model_class.from_pretrained(name, dtype=dtype, **kwargs, **options)
    return tokenizer, model.to(device).eval()


def length_batches(items: Sequence[Sized], maximum: int, max_padded_size: int) -> Iterator[list[int]]:
    indices = sorted(range(len(items)), key=lambda index: (len(items[index]), index))
    batch: list[int] = []
    for index in indices:
        if batch and (len(batch) == maximum or (len(batch) + 1) * len(items[index]) > max_padded_size):
            yield batch
            batch = []
        batch.append(index)
    if batch:
        yield batch


def large_cuda_batches(device: str) -> bool:
    return device == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 11 * 2**30


def decode_with_split(batch: list[int], decode: Callable[[list[int]], list[str]]) -> list[str]:
    try:
        return decode(batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    torch.cuda.empty_cache()
    midpoint = len(batch) // 2
    return decode_with_split(batch[:midpoint], decode) + decode_with_split(batch[midpoint:], decode)


class Embedder:
    def __init__(self, device: str):
        self.device = device
        self.tokenizer, self.model = load_model("embedding", AutoModel, device, use_safetensors=False)
        self.truncated = 0

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> np.ndarray:
        output = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        self.truncated = 0
        batches = length_batches(texts, 96 if self.device == "cuda" else 16, 26_000)
        for batch in batches:
            ids = self.tokenizer([texts[i] for i in batch], verbose=False)["input_ids"]
            self.truncated += sum(len(row) > 8192 for row in ids)
            inputs = self.tokenizer.pad({"input_ids": [row[:8192] for row in ids]}, return_tensors="pt")
            vectors = self.model(**inputs.to(self.device)).last_hidden_state[:, 0].float()
            output[batch] = torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()
        if not np.isfinite(output).all():
            raise RuntimeError("The embedding model produced non-finite vectors")
        return output


def parse_propositions(raw: str, source: str) -> tuple[list[str], bool]:
    try:
        values = json.loads(raw)
    except json.JSONDecodeError:
        values = None
    if isinstance(values, list) and all(isinstance(item, str) for item in values):
        unique = list(dict.fromkeys(item.strip() for item in values if item.strip()))
        if unique:
            return unique, False
    return [source[left:right].strip() for left, right in sentence_spans(source, 0, len(source)) if source[left:right].strip()], True


@torch.inference_mode()
def propositions(inputs: list[PropositionInput], device: str, checkpoint: Path, converted: Path) -> tuple[list[Chunk], dict]:
    settings = fast_propositions.backend(device)
    accelerated = settings["runtime"] == "CTranslate2"
    if accelerated:
        name, revision = MODEL_SPECS["proposition"]
        print(f"Loading {name} via CTranslate2 ({settings['precision']})", flush=True)
        tokenizer, model = fast_propositions.open_translator(name, revision, converted, settings)
    else:
        tokenizer, model = load_model("proposition", AutoModelForSeq2SeqLM, device, use_safetensors=True)
    prompts = [item.prompt for item in inputs]
    prompt_ids = tokenizer(prompts, verbose=False)["input_ids"]
    oversized = sum(len(ids) > 512 for ids in prompt_ids)
    all_outputs: list[list[str]] = [[] for _ in inputs]
    failures = 0
    if accelerated:
        maximum, padded_limit = 384, 150_000
    else:
        maximum = 24 if device == "cuda" else 4
        padded_limit = 5_000

    def decode_rows(indices: list[int]) -> list[str]:
        rows = [prompt_ids[index] for index in indices]
        if accelerated:
            limit = 16_000 if large_cuda_batches(device) else 8_000
            return fast_propositions.decode(tokenizer, model, rows, limit)
        tensors = tokenizer.pad({"input_ids": rows}, return_tensors="pt").to(device)
        if device == "cuda":
            generated = greedy_decode(model, tensors, 512)
        else:
            generated = model.generate(**tensors, max_new_tokens=512, do_sample=False, num_beams=1)
        return tokenizer.batch_decode(generated, skip_special_tokens=True)

    time_started = perf_counter()
    processed = 0
    for number, batch in enumerate(length_batches(prompt_ids, maximum, padded_limit), 1):
        path = checkpoint / f"{number:04}.json"
        if path.exists():
            decoded = read_json(path)
        else:
            valid = [position for position, index in enumerate(batch) if len(prompt_ids[index]) <= 512]
            decoded = [""] * len(batch)
            if valid:
                values = decode_with_split([batch[position] for position in valid], decode_rows)
                for position, value in zip(valid, values, strict=True):
                    decoded[position] = value
            write_json(path, decoded, compact=True)
        for index, value in zip(batch, decoded, strict=True):
            all_outputs[index], fallback = parse_propositions(value, inputs[index].content)
            failures += fallback
        processed += len(batch)
        if number == 1 or processed == len(inputs) or number % (3 if accelerated else 12) == 0:
            print(f"  Dense X: {processed}/{len(inputs)} passages, {perf_counter() - time_started:.0f} seconds", flush=True)
    chunks = [
        Chunk(item.doc_id, text, ((item.page, 0, len(text)),))
        for item, texts in zip(inputs, all_outputs, strict=True) for text in texts
    ]
    return chunks, {"input_passages": len(inputs), "sentence_fallbacks": failures, "oversized_inputs": oversized}


def answer_prompt(tokenizer, query: str, context: str | None, instruction: str | None = None) -> str:
    short_answer = "Respond with only a short English answer without explanation. If unsure, write UNKNOWN."
    if context is None:
        instruction = instruction or f"Answer the question using your knowledge. {short_answer}"
        user = query
    else:
        instruction = instruction or f"Answer the question using the paper excerpts supplied as reference material. {short_answer}"
        user = f"Paper excerpts:\n{context}\n\n{query}"
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class Answerer:
    def __init__(self, device: str):
        self.device = device
        self.tokenizer, self.model = load_model("answer", AutoModelForCausalLM, device, use_safetensors=True)
        self.tokenizer.padding_side = "left"

    @torch.inference_mode()
    def generate(
        self, queries: list[str], contexts: list[str | None], *,
        instruction: str | None = None, max_new_tokens: int = 48,
        batch_limit: tuple[int, int] | None = None,
    ) -> list[str]:
        prompts = [answer_prompt(self.tokenizer, query, context, instruction) for query, context in zip(queries, contexts, strict=True)]
        prompt_ids = self.tokenizer(prompts, add_special_tokens=False, verbose=False)["input_ids"]
        answers = [""] * len(prompts)
        default = (12, 12_000) if self.device == "cuda" else (2, 8_000)
        maximum, padded_limit = batch_limit or default

        def decode_rows(batch: list[int]) -> list[str]:
            inputs = self.tokenizer.pad({"input_ids": [prompt_ids[index] for index in batch]}, return_tensors="pt").to(self.device)
            start = inputs["input_ids"].shape[1]
            ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
            return self.tokenizer.batch_decode(ids[:, start:], skip_special_tokens=True)

        for batch in length_batches(prompt_ids, maximum, padded_limit):
            for index, text in zip(batch, decode_with_split(batch, decode_rows), strict=True):
                clean = text.strip().removeprefix("Answer:").strip()
                answers[index] = clean
        return answers


def release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def environment(device: str) -> dict:
    return {
        "torch": str(torch.__version__), "transformers": transformers.__version__, "numpy": np.__version__,
        "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "proposition_backend": fast_propositions.backend(device),
        "model_revisions": {role: {"id": name, "revision": revision} for role, (name, revision) in MODEL_SPECS.items()},
    }
