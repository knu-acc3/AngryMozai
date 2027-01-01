"""Скачивает недостающие готовые модели и сверяет SHA-256. Запускается из setup.bat."""
import hashlib
import os
import shutil
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
WEIGHTS = ROOT / "weights"
# Наша модель лежит в репозитории частями: GitHub не принимает файлы больше 100 МБ.
OWN = {
    "model.onnx": "2b73bacfa293de7f7ebd69d1f47198feb879a3c8b47bbf8f2b778e530cf80f44",
    "model_cpu.onnx": "b3492533dcd15a7dc5c52403c1ce8460a34924b95953961cc6f17f4fbc5bbff8",
}
SPEAKERS = "https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX/resolve/main/onnx/"
FILES = {
    "speakers/model.onnx": (SPEAKERS + "model_fp16.onnx", "286f56d64d80755eb0c84f9158c3620c9eccccb84ec53b48942c3795cf5a0c7b"),
    "speakers/model_fp16.onnx_data": (SPEAKERS + "model_fp16.onnx_data", "affecf841c462d78c86b56a6eee6216b119809285bcbdb4d5c4d541810e9d317"),
    "vad/silero_vad.onnx": (
        "https://github.com/snakers4/silero-vad/raw/refs/tags/v6.3/src/silero_vad/data/silero_vad.onnx", "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 22):
            value.update(block)
    return value.hexdigest()


def assemble():
    """Собирает models/emotion из частей. Готовую (в том числе переобученную) модель не трогает."""
    folder = MODELS / "emotion"
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in OWN.items():
        target = folder / name
        if target.is_file():
            continue
        parts = sorted(WEIGHTS.glob(name + ".part*"))
        if not parts:
            raise SystemExit(f"Нет частей {name} в папке weights: скачайте репозиторий заново.")
        print("Собираю", name, flush=True)
        temp = target.with_name(name + ".tmp")
        with temp.open("wb") as out:
            for part in parts:
                out.write(part.read_bytes())
        if digest(temp) != expected:
            temp.unlink()
            raise SystemExit(f"Контрольная сумма не совпала: {name}")
        os.replace(temp, target)
    if not (folder / "meta.json").is_file():
        shutil.copyfile(WEIGHTS / "meta.json", folder / "meta.json")


def main():
    assemble()
    for name, (url, expected) in FILES.items():
        target = MODELS / name
        if target.is_file() and digest(target) == expected:
            print("Есть", name)
            continue
        print("Скачиваю", name, flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        with requests.get(url, stream=True, timeout=60) as response, part.open("wb") as f:
            response.raise_for_status()
            for block in response.iter_content(1 << 20):
                f.write(block)
        if digest(part) != expected:
            part.unlink()
            raise SystemExit(f"Контрольная сумма не совпала: {name}")
        os.replace(part, target)
    print("Все модели на месте")


if __name__ == "__main__":
    main()
