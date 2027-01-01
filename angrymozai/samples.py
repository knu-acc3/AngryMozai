"""Фразы из игры для проверки и обучения модели.

Сохраняются, только пока сбор включён в окне. После перезапуска программы он всегда выключен.
Папка samples: new — ждут разметки, остальные названы по интонации. Никуда не отправляются.
"""
from itertools import zip_longest
import time
import wave

import numpy as np

from .config import ROOT
from .tracker import PAUSE_S, RATE, TONES

SAMPLES = ROOT / "samples"
MIN_S, MAX_S = 1.0, 8.0
LIMIT = 500             # Столько неразмеченных фраз храним, дальше ждём разметки.


def waiting(folder=SAMPLES, shuffle=None):
    """Неразмеченные фразы. Ответы модели чередуются, чтобы редкие эмоции не ждали конца очереди."""
    groups = {}
    for path in sorted((folder / "new").glob("*.wav"), key=shuffle and (lambda _: shuffle())):
        groups.setdefault(path.stem.rsplit("_", 1)[-1], []).append(path)
    return [path for row in zip_longest(*groups.values()) for path in row if path]


def counts(folder=SAMPLES):
    return {tone: sum(1 for _ in (folder / tone).glob("*.wav")) for tone in TONES}


def put(path, tone, folder=SAMPLES):
    """Переносит фразу в папку интонации (или обратно в new)."""
    target = folder / tone / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    return path.replace(target)


def read(path):
    with wave.open(str(path), "rb") as f:
        return np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768


class Collector:
    """Складывает чистую речь каждого голоса в файлы. Работает в потоке анализа."""

    def __init__(self, emit, folder=SAMPLES, tag="", limit=LIMIT):
        self.emit, self.folder, self.tag, self.limit = emit, folder, tag, limit
        self.on = False             # Меняет окно.
        self.parts = {}             # Номер голоса -> [куски, длина, когда слышали].
        self.saved = 0

    def hear(self, number, samples, now):
        if not self.on:
            return
        part = self.parts.setdefault(number, [[], 0, now])
        part[0].append(samples.copy())
        part[1] += len(samples)
        part[2] = now

    def finish(self, now, voices):
        """Сохраняет законченные фразы. voices нужны, чтобы записать догадку модели."""
        if not self.on:
            self.parts.clear()
            return
        for number, (chunks, size, heard) in list(self.parts.items()):
            if now - heard <= PAUSE_S and size < MAX_S * RATE:
                continue
            del self.parts[number]
            if size < MIN_S * RATE:
                continue
            guess = voices[number].tone if number in voices else None
            try:
                full = self.limit and len(waiting(self.folder)) >= self.limit
                if not full:
                    self._save(np.concatenate(chunks), number, guess)
            except OSError as exc:
                self._stop(f"Фраза не сохранилась: {exc.strerror or exc}")
                return
            if full:
                self._stop(f"Накопилось {self.limit} фраз. Разметьте их, чтобы собирать дальше.")
                return

    def _stop(self, reason):
        self.on = False
        self.parts.clear()
        self.emit({"type": "collect_off", "reason": reason})

    def _save(self, audio, number, guess):
        # Тихие голоса поднимаем: интонация от громкости не зависит, а слушать их при разметке надо.
        audio = audio * min(1000, 0.7 / max(float(np.abs(audio).max()), 1e-9))
        self.saved += 1
        name = f"{self.tag}{time.strftime('%Y%m%d-%H%M%S')}-{self.saved % 1000:03d}_{number}_{guess or 'none'}"
        target = self.folder / "new" / f"{name}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        draft = target.with_suffix(".part")
        with wave.open(str(draft), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes((audio * 32767).astype(np.int16).tobytes())
        draft.replace(target)
