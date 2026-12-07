import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


_cuda_directory = None


def backend(device: str) -> dict:
    if device == "cuda":
        try:
            runtime = version("ctranslate2")
        except PackageNotFoundError:
            pass
        else:
            precision = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
            return {"runtime": "CTranslate2", "version": runtime, "precision": precision}
    return {"runtime": "Transformers", "version": version("transformers")}


def open_translator(name: str, revision: str, cache: Path, settings: dict):
    global _cuda_directory
    if os.name == "nt" and _cuda_directory is None:
        _cuda_directory = os.add_dll_directory(str(Path(torch.__file__).parent / "lib"))
    import ctranslate2

    cache.mkdir(parents=True, exist_ok=True)
    precision = settings["precision"]
    path = cache / f"dense-x-{revision}-{settings['version']}-{precision}"
    if not ctranslate2.contains_model(str(path)):
        source = snapshot_download(
            name, revision=revision, token=False,
            allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"],
        )
        with TemporaryDirectory(dir=cache) as temporary:
            candidate = Path(temporary) / "model"
            converter = ctranslate2.converters.TransformersConverter(source)
            converter.convert(str(candidate), quantization=precision)
            candidate.replace(path)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, token=False, trust_remote_code=False)
    translator = ctranslate2.Translator(str(path), device="cuda", compute_type=precision)
    return tokenizer, translator


def decode(tokenizer, translator, rows: list[list[int]], max_padded_tokens: int) -> list[str]:
    token_rows = [tokenizer.convert_ids_to_tokens(row) for row in rows]
    outputs = translator.translate_batch(
        token_rows, beam_size=1, min_decoding_length=0, max_decoding_length=512, max_input_length=0,
        max_batch_size=max_padded_tokens, batch_type="tokens",
    )
    return [
        tokenizer.decode(tokenizer.convert_tokens_to_ids(result.hypotheses[0]), skip_special_tokens=True)
        for result in outputs
    ]
