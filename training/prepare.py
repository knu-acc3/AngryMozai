"""Скачивает GigaAM v4 и открытые наборы эмоциональной речи и складывает речь в training/data, около 50 ГБ.

У каждого набора свои метки, поэтому каждой записи соответствует множество наших интонаций:
«happy» может быть и радостью, и восторгом. Множества хранятся битовой маской.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
import threading
import time
from urllib.parse import quote
import zlib

import numpy as np
import requests

from scenes import REFERENCES, TONES
from vr_sound import RATE, load, trim

DATA = Path(__file__).resolve().parent / "data"
RAW = DATA / "raw"
HUB = "https://huggingface.co/"
GIGAAM = ("https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/v4_ssl.ckpt", "22f509eba66cd723e06995e650ae99e8")
PIECE_S = 8             # Длинные записи режем на куски.
JOY = ("positive", "enthusiasm")
FUN = ("positive", "enthusiasm", "amused")

# Метка набора -> наши интонации. Чего нет в списке, то не берём.
COMMON = {
    "neutral": ("neutral",), "calm": ("neutral",),
    "anger": ("angry",), "angry": ("angry",),
    "happiness": FUN, "happy": FUN, "joy": FUN,
    "excitement": ("enthusiasm",), "enthusiasm": ("enthusiasm",),
    "sadness": ("sad",), "sad": ("sad",),
    "fear": ("fear",), "fearful": ("fear",), "scared": ("fear",), "anxiety": ("fear",),
    "surprise": ("surprise",), "surprised": ("surprise",),
    "disgust": ("disgust",), "disgusted": ("disgust",),
    "tiredness": ("tired",), "sleepiness": ("tired",), "sleepy": ("tired",), "boredom": ("tired",),
    "amused": ("amused",), "laughing": ("amused",),
}
EXACT = COMMON | {"happiness": ("positive",), "positive": ("positive",)}     # Радость и восторг размечены отдельно.
SPLIT_JOY = COMMON | {"happy": JOY, "joy": JOY, "happiness": JOY}            # Отдельно размечен только смех.
DUSHA = {"neutral": ("neutral",), "angry": ("angry",), "sad": ("sad",), "positive": FUN}
EARS = {
    "neutral": ("neutral",), "serenity": ("neutral",), "contentment": ("positive",), "adoration": ("positive",),
    "cuteness": ("positive",), "pride": JOY, "extasy": ("enthusiasm",), "amazement": ("surprise", "enthusiasm"),
    "amusement": ("amused", "positive"), "anger": ("angry",), "disgust": ("disgust",), "fear": ("fear",),
    "distress": ("fear", "sad"), "sadness": ("sad",), "disappointment": ("sad",),
}


def bits(tones):
    return sum(1 << TONES.index(t) for t in tones)


def dialogs_split(voice, path):
    """Света целиком проверочная: её голос модель при обучении не слышит."""
    if voice != "S":
        return "train"
    part = re.search(r"part(\d+)", path)
    return "val" if int(part[1]) % 2 else "test"


def ears(row, shard):
    voice, name = row["name"].split("/")
    kind = name.split("_")
    if kind[0] == "emo":
        label = kind[1]
    elif kind[0] in ("rainbow", "sentences") and kind[2] != "whisper":
        label = "neutral"               # Громко, быстро, высоко, низко — но без эмоции.
    else:
        return None
    return label, voice, "test" if shard.startswith("test") else "val" if shard.startswith("val") else "train"


def berst(row, shard):
    label = "enthusiasm" if row["affect"] == "joy" and row["shout_level"] == "shout" else row["affect"]
    return label, row["user_id"], {"train": "train", "test": "test"}.get(shard.split("-")[0], "val")


def resd(row, shard):
    place = row["name"].replace(" ", "_").split("_")
    if shard.startswith("test"):
        return row["emotion"], place[0], "test"
    return row["emotion"], place[0], "val" if place[0].isdigit() and int(place[0]) % 8 == 0 else "train"


def cameo(row, shard):
    if row["dataset"] == "RESD":        # Есть отдельно, со своим делением.
        return None
    voice = f"{row['dataset']}_{row['speaker_id']}"
    return row["emotion"], voice, "val" if zlib.crc32(voice.encode()) % 12 == 0 else "train"


def talk(row, _):
    """Живые интервью: спокойная речь здесь оживлённая, без неё модель видит эмоции в обычном разговоре."""
    if row["data_name"] != "VoxCeleb":
        return None
    label = "laughs" if "😂" in row["Result"] or "🤣" in row["Result"] else row["Emotion"]
    part = zlib.crc32(row["speaker_id"].encode()) % 8
    return label, row["speaker_id"], "val" if part == 0 else "test" if part == 1 else "train"


def podcast(row, _):
    """Русские подкасты без меток: их расставляет label.py по ответам обученных моделей."""
    return ("?", row["source_file"].split("__")[-1].split("_")[0], "train") if float(row["duration"]) > 1.5 else None


def emov(row, _):
    text = " ".join(row["raw_text"])
    label = re.search(r"Emotion: (\w+)", text)[1].lower()
    return label, re.search(r"Gender: (\w+)", text)[1], "train"


def mead(name):
    voice, label = Path(name).stem.split("_")[:2]
    return label, voice, "val" if voice in ("M003", "W009", "M019", "W021") else "train"


# Набор -> где лежит, какие файлы, метки, как разобрать строку. Дальше доли в train.py.
SETS = {
    "repv": ("Aniemore/REPV", r"\.parquet$", EXACT, lambda r, f: (
        r["emotion"], r["file"], "train" if f.startswith("train") else "val" if zlib.crc32(r["file"].encode()) % 2 else "test")),
    "resd": ("Aniemore/resd_annotated", r"\.parquet$", EXACT, resd),
    "dialogs": ("langswap/dialogs-ru-emotional-conversations", r"\.wav$|^metadata\.csv$", SPLIT_JOY, None),
    "cameo": ("amu-cai/CAMEO", r"\.parquet$", COMMON, cameo),
    "berst": ("Rosie-Lab/BERSt", r"^data/.*\.parquet$", SPLIT_JOY, berst),
    "ears": ("philgzl/ears", r"\.parquet$", EARS, ears),
    "talk": ("deepvk/NonverbalTTS", r"\.parquet$", COMMON | {"laughs": ("amused", "positive")}, talk),
    "emov": ("CLAPv2/EmoV_DB", r"\.parquet$", COMMON, emov),
    "dusha_check": ("nixiieee/dusha_balanced", r"data/test-", DUSHA, lambda r, _: (
        r["emotion"], "", "val" if zlib.crc32(r["audio"]["bytes"][-4000:]) % 2 else "test")),
    # 30 частей из 48: почти сто тысяч записей, дальше растёт только место на диске.
    "dusha": ("xbgoose/dusha", r"data/train-000[0-2]\d-of", DUSHA, lambda r, _: (r["emotion"], "", "train")),
    "dusha_more": ("xbgoose/dusha", r"data/train-000(3\d|4[0-7])-of", DUSHA, lambda r, _: (r["emotion"], "", "train")),
    "meld": ("ajyy/MELD_audio", r"\.tar\.gz$|^(train|dev|test)\.csv$", COMMON, None),
    "improv": ("nytopop/expresso-conversational", r"\.parquet$",
               SPLIT_JOY | {k: ("neutral",) for k in ("default", "fast", "projected", "enunciated", "narration")}
               | {"bored": ("tired",), "awe": ("surprise", "enthusiasm")}, lambda r, _: (r["style"], r["speaker_id"], "train")),
    # Файлы разложены по контрольной сумме, поэтому любые 16 частей — случайная выборка.
    "podcast": ("TeraTTS/podcasts", r"train-0000\d-of|train-0001[0-5]-of", {"?": ()}, podcast),
    "emodb": ("renumics/emodb", r"\.parquet$", COMMON, lambda r, _: (r["emotion"], f"{r['age']}_{r['gender']}", "train")),
    "mead": ("bitwisemind/mead_dataset_level_2_n_level_3_audio_file", r"\.tar$", COMMON, None),
    "jvnv": ("asahi417/jvnv-emotional-speech-corpus", r"\.parquet$", COMMON, lambda r, _: (r["style"], r["speaker_id"], "train")),
    "expresso": ("ylacombe/expresso", r"\.parquet$", SPLIT_JOY | {k: ("neutral",) for k in ("default", "enunciated", "emphasis")},
                 lambda r, _: (r["style"], r["speaker_id"], "train")),
    "emilia": ("ASLP-lab/Emo-Emilia", r"\.wav$|\.jsonl$", COMMON, None),
}


LINE = threading.local()        # Своё соединение на поток: в Dialogs десять тысяч мелких файлов.


def fetch(job):
    url, target, size, digest = job
    if target.exists() and size in (None, target.stat().st_size):
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if not hasattr(LINE, "web"):
        LINE.web = requests.Session()
    for attempt in range(8):
        try:
            have = part.stat().st_size if part.exists() and size else 0
            with LINE.web.get(url, stream=True, timeout=60, headers={"Range": f"bytes={have}-"} if have else {}) as r:
                if r.status_code == 429:        # Просят подождать.
                    time.sleep(int(r.headers.get("Retry-After", 60)))
                    continue
                r.raise_for_status()
                with part.open("ab" if r.status_code == 206 else "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            if size not in (None, part.stat().st_size):
                part.unlink()
                raise OSError("размер не совпал")
            if digest and hashlib.md5(part.read_bytes()).hexdigest() != digest:
                part.unlink()
                raise OSError("контрольная сумма не совпала")
            part.replace(target)
            return target.stat().st_size
        except (OSError, requests.RequestException) as exc:
            problem = exc
            time.sleep(3 * attempt + 2)
    raise RuntimeError(f"Не скачалось: {url}: {problem}")


def files_of(repo, pattern):
    url = f"{HUB}api/datasets/{repo}/tree/main?recursive=true"
    while url:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        for item in r.json():
            if item["type"] == "file" and re.search(pattern, item["path"]):
                yield (f"{HUB}datasets/{repo}/resolve/main/{quote(item['path'])}", RAW / repo.split("/")[1] / item["path"],
                       item["size"], None)
        url = r.links.get("next", {}).get("url")


def pack(audio):
    return (np.clip(trim(audio), -1, 1) * 32767).astype(np.int16)


def sound_of(row):
    for value in row.values():
        if isinstance(value, dict) and "bytes" in value:
            return value["bytes"]
        if isinstance(value, bytes):
            return value
    return np.array(row["speech"], np.float32)      # REPV хранит готовые отсчёты 16 кГц.


def rows_of(name, path):
    """Строки одного файла: звук, метка, голос, часть набора."""
    _, _, labels, parse = SETS[name]
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        table = pq.ParquetFile(path)
        features = json.loads((table.schema_arrow.metadata or {}).get(b"huggingface", b"{}")).get("info", {}).get("features", {})
        names = features.get("emotion", {}).get("names")
        for batch in table.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                if names:
                    row["emotion"] = names[row["emotion"]]
                found = parse(row, path.name)
                if found and found[0] in labels:
                    yield sound_of(row), *found
    elif path.name.endswith(".tar.gz"):         # MELD: реплики из сериала, метки в таблице рядом.
        part = path.name.split(".")[0]
        with (path.parent.parent / f"{part}.csv").open(encoding="utf-8", errors="replace", newline="") as f:
            marks = {f"dia{r['Dialogue_ID']}_utt{r['Utterance_ID']}": (r["Emotion"], r["Speaker"]) for r in csv.DictReader(f)}
        with tarfile.open(path) as pack_file:
            for item in pack_file:
                label, voice = marks.get(Path(item.name).stem, ("", ""))
                if item.isfile() and label in labels:
                    yield pack_file.extractfile(item).read(), label, voice, "val" if part == "dev" else part
    elif path.suffix == ".tar":
        with tarfile.open(path) as pack_file:
            for item in pack_file:
                if item.isfile() and item.name.endswith(".wav"):
                    found = mead(item.name)
                    if found[0] in labels:
                        yield pack_file.extractfile(item).read(), *found
    elif path.name == "metadata.csv":
        for line in path.read_text(encoding="utf-8-sig").splitlines()[1:]:
            place, voice, _, label = line.split("|")[:4]
            if label in labels and (path.parent / place).exists():
                yield (path.parent / place).read_bytes(), label, voice, dialogs_split(voice, place)
    elif path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            place = path.parent / "wav" / Path(row["wav"]).name
            if row["emotion"] in labels and place.exists():
                yield place.read_bytes(), row["emotion"], place.stem[:2], "test"


def convert(job):
    """Один исходный файл -> отрезки int16 на диске и список записей. Память не копит."""
    name, number, path = job
    labels, out, places, seen = SETS[name][2], {}, {}, []
    for sound, label, voice, split in rows_of(name, path):
        try:
            audio = pack(sound if isinstance(sound, np.ndarray) else load(sound))
        except Exception as exc:  # noqa: BLE001 — в больших наборах попадаются битые файлы.
            print("пропущено", name, str(exc)[:80], flush=True)
            continue
        if split not in out:
            places[split] = DATA / f"{name}_{split}.{number}.part"
            out[split] = places[split].open("wb")
        size = PIECE_S * RATE if len(audio) > 1.5 * PIECE_S * RATE else max(1, len(audio))
        for at in range(0, len(audio), size):
            piece = audio[at:at + size]
            if len(piece) > 0.8 * RATE:
                piece.tofile(out[split])
                seen.append((split, len(piece), bits(labels[label]), voice, zlib.crc32(piece[:RATE].tobytes())))
    for f in out.values():
        f.close()
    return places, seen


def save(name, parts, drop=frozenset()):
    """Склеивает отрезки в один файл на часть набора. drop — отпечатки записей из проверки."""
    index = {}
    for places, seen in parts:
        at = dict.fromkeys(places, 0)
        streams = {s: p.open("rb") for s, p in places.items()}
        for split, size, yes, voice, mark in seen:
            data = streams[split].read(2 * size)
            if split == "train" and mark in drop:
                continue
            if split not in index:
                index[split] = [(DATA / f"{name}_{split}.i16").open("wb"), [], [], [], []]
            index[split][0].write(data)
            for store, value in zip(index[split][1:], (size, yes, voice, mark)):
                store.append(value)
            at[split] += size
        for split, stream in streams.items():
            stream.close()
            places[split].unlink()
    for split, (stream, sizes, yes, voice, mark) in index.items():
        stream.close()
        np.savez(DATA / f"{name}_{split}_index.npz", ends=np.cumsum([0] + sizes), yes=np.array(yes, np.uint16),
                 voice=np.array(voice), mark=np.array(mark, np.uint32))
        groups = {"+".join(t for i, t in enumerate(TONES) if m >> i & 1): int(np.sum(np.array(yes) == m)) for m in np.unique(yes)}
        print(f"{name}_{split}: {len(sizes)} записей, {sum(sizes) / RATE / 3600:.1f} ч, {groups}", flush=True)


def elevenlabs():
    rows = json.loads((REFERENCES / "voices.json").read_text(encoding="utf-8"))
    places, seen = {s: DATA / f"voices_{s}.0.part" for s in ("train", "val", "test")}, []
    out = {s: p.open("wb") for s, p in places.items()}
    for r in rows:
        if (REFERENCES / r["path"]).exists():
            split = "val" if r["voice"] in ("Bill", "Alice") else r["split"]
            audio = pack(load(REFERENCES / r["path"]))
            audio.tofile(out[split])
            seen.append((split, len(audio), bits([r["label"]]), r["voice"], 0))
    for f in out.values():
        f.close()
    return places, seen


def main():
    only = sys.argv[1:] or list(SETS)
    fetch((GIGAAM[0], RAW / "v4_ssl.ckpt", None, GIGAAM[1]))
    if not (DATA / "voices_train_index.npz").exists():
        save("voices", [elevenlabs()])
    drop = set()
    with ProcessPoolExecutor(3) as pool, ThreadPoolExecutor(12) as net:
        for name in only:
            repo, pattern, *_ = SETS[name]
            if not any((DATA / f"{name}_{s}_index.npz").exists() for s in ("train", "val", "test")):
                found = list(files_of(repo, pattern))
                list(net.map(fetch, found))
                paths = sorted(t for _, t, _, _ in found if t.suffix != ".wav")
                save(name, pool.map(convert, [(name, i, p) for i, p in enumerate(paths)]), drop)
                shutil.rmtree(RAW / repo.split("/")[1])      # Исходники больше не нужны, место дорого.
            if name == "dusha_check":
                drop = {m for p in DATA.glob(f"{name}_*_index.npz") for m in np.load(p)["mark"].tolist()}


if __name__ == "__main__":
    main()
