"""Сценки для одного-трёх голосов с разметкой: кто говорит и с какой интонацией, шаг 10 мс."""
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from vr_sound import RATE, load, music, noise, opus, rms, room_test, trim

REFERENCES = Path(__file__).resolve().parents[1] / "references"
# Порядок тот же, что в angrymozai/tracker.py. Реплики ElevenLabs есть только для первых пяти.
TONES = ("neutral", "angry", "positive", "enthusiasm", "sad", "fear", "surprise", "disgust", "amused", "tired")


def build(seed, people=2, seconds=60, mode="game"):
    """Возвращает звук, активность [кадры, люди], интонацию [кадры, люди] и имена голосов. Голоса только проверочные."""
    rng = np.random.default_rng(seed)
    rows = [r for r in json.loads((REFERENCES / "voices.json").read_text(encoding="utf-8"))
            if r["split"] == "test" and (REFERENCES / r["path"]).exists()]
    who = rng.choice(sorted({r["voice"] for r in rows}), people, replace=False)
    size = seconds * RATE
    mix = np.zeros(size, np.float32)
    active = np.zeros((seconds * 100, people), bool)
    tone = np.full((seconds * 100, people), -1)
    # Своё расстояние, комната и громкость у каждого на всю сценку.
    places = [dict(gain=10 ** (rng.uniform(-30, -18) / 20), cut=rng.uniform(4500, 7600),
                   echo=room_test(rng), level=float(rng.uniform(0.8, 0.98))) for _ in range(people)]
    mood = rng.permutation(5)[:people]
    at, person, turn = RATE // 2, 0, 0
    while at < size - RATE:
        # Человек держит одну интонацию несколько реплик, затем она меняется.
        index = (mood[person] + turn // (people * 3) * (1 + person)) % 5
        choices = [r for r in rows if r["voice"] == who[person] and r["label"] == TONES[index]]
        audio = trim(load(REFERENCES / choices[rng.integers(len(choices))]["path"]), 0)
        place = places[person]
        if mode == "game":
            audio = opus(audio, place["level"])
            audio = sosfilt(butter(3, place["cut"], "low", fs=RATE, output="sos"), audio)
            audio = fftconvolve(audio, place["echo"])[:len(audio) + 3000]
        audio = (audio / rms(audio) * place["gain"])[:size - at]
        mix[at:at + len(audio)] += audio.astype(np.float32)
        peaks = np.abs(audio[:len(audio) // 160 * 160]).reshape(-1, 160).max(axis=1)
        speech = np.convolve(peaks > peaks.max() * 0.03, np.ones(25), "same") > 0
        first = at // 160
        speech = speech[:len(active) - first]
        active[first:first + len(speech), person] |= speech
        tone[first:first + len(speech), person][speech] = index
        gap = -rng.uniform(0.2, 0.8) if rng.random() < 0.12 else rng.uniform(0.15, 1.0)
        at = max(RATE // 2, at + len(audio) + int(gap * RATE))
        turn += 1
        if people > 1 and rng.random() < 0.75:
            person = int(rng.choice([p for p in range(people) if p != person]))
    if mode == "game":
        level = rms(mix[mix != 0])
        for extra, snr in ((noise(rng, size, 0.8), rng.uniform(18, 30)), (music(rng, size), rng.uniform(14, 26))):
            mix = mix + extra * level / rms(extra) * 10 ** (-snr / 20)
    return np.asarray(mix, np.float32), active, tone, list(who)
