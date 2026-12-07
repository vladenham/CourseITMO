import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as file:
        temporary = Path(file.name)
        json.dump(value, file, ensure_ascii=False, indent=None if compact else 2, allow_nan=False)
        file.write("\n")
    os.replace(temporary, path)
