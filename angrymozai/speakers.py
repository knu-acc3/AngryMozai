"""Кто говорит сейчас: потоковая Nemotron 3 Diarization (до 8 голосов).

Правила кэша голосов повторяют Nemotron3DiarizationSpeakerCache из Hugging Face
Transformers (Apache 2.0), здесь они переписаны на numpy для ONNX Runtime.
"""
import math

import numpy as np

from .features import DiarizerMel

VOICES = 8
STACK = 8          # Кадров по 10 мс в одном кадре энкодера.
CACHE = 264
FIFO = 264
POP = 222
SILENCE_SLOTS = 1
_BUDGET = CACHE // VOICES - SILENCE_SLOTS


def _boost(scores, count, value):
    top = np.argpartition(-scores, count - 1, axis=0)[:count]
    np.put_along_axis(scores, top, np.take_along_axis(scores, top, 0) + value, 0)


def compress(embeds, probs, silence):
    """Оставляет самые показательные кадры каждого голоса, сгруппированные по голосам."""
    count = len(probs)
    logp = np.log(np.maximum(probs, 0.25))
    logq = np.log(np.maximum(1 - probs, 0.25))
    scores = logp - logq + logq.sum(axis=1, keepdims=True) - math.log(0.5)
    speech = probs > 0.5
    scores[~speech] = -np.inf
    positive = scores > 0
    enough = positive.sum(axis=0, keepdims=True) >= math.floor(_BUDGET * 0.5)
    scores[~positive & speech & enough] = -np.inf
    scores[CACHE:] += 0.05
    _boost(scores, math.floor(_BUDGET * 0.75), -2 * math.log(0.5))
    _boost(scores, math.floor(_BUDGET * 1.5), -math.log(0.5))
    scores = np.concatenate((scores, np.full((SILENCE_SLOTS, VOICES), np.inf)))
    rows = len(scores)
    flat = scores.T.ravel()
    best = np.argpartition(-flat, CACHE - 1)[:CACHE]
    end = rows * VOICES
    best = np.sort(np.where(flat[best] == -np.inf, end, best))
    frames = np.where(best == end, count, np.minimum(best % rows, count))
    embeds = np.concatenate((embeds, silence.reshape(1, -1)))
    probs = np.concatenate((probs, np.zeros((1, VOICES), probs.dtype)))
    return embeds[frames], probs[frames]


class Diarizer:
    """feed() принимает звук 16 кГц и отдаёт [кадры по 10 мс, 8] вероятностей речи."""

    def __init__(self, session, chunk=3, ahead=1):
        self.session = session
        self.chunk, self.ahead = chunk, ahead
        self.mel = DiarizerMel()
        self.input = np.zeros((1, CACHE + FIFO, 512), np.float32)
        self.mask = np.zeros((1, CACHE + FIFO + chunk + ahead), np.int64)
        self.reset()

    def reset(self):
        self.mel.reset()
        self.frames = np.empty((0, DiarizerMel.BANDS), np.float32)
        self.cache = np.empty((0, 512), np.float32)
        self.cache_probs = np.empty((0, VOICES), np.float32)
        self.fifo = np.empty((0, 512), np.float32)
        self.compressed = False

    def feed(self, samples):
        self.frames = np.concatenate((self.frames, self.mel.feed(samples)))
        need = (self.chunk + self.ahead) * STACK
        while len(self.frames) >= need:
            yield self._step(self.frames[:need])
            self.frames = self.frames[self.chunk * STACK:]

    def _step(self, mel):
        cached = np.concatenate((self.cache, self.fifo))
        logits, embeds, silence = self._run(mel, cached)
        probs = 1 / (1 + np.exp(-logits.astype(np.float32)))
        coarse = probs.reshape(-1, STACK, VOICES).mean(axis=1)
        start = len(cached)
        self._push(embeds[:self.chunk], coarse, start, silence)
        return probs[start * STACK:(start + self.chunk) * STACK]

    def _run(self, mel, cached):
        # Размер входа постоянный, чтобы видеокарта не готовила расчёт заново на каждом шаге.
        # Пустое место стоит впереди и закрыто маской, позиции в модели относительные.
        blank = CACHE + FIFO - len(cached)
        self.input[0, :blank] = 0
        self.input[0, blank:] = cached
        self.mask[0, :blank] = 0
        self.mask[0, blank:] = 1
        logits, embeds, silence = self.session.run(("logits", "chunk_embeds", "silence_embeds"), {
            "input_features": mel[None], "cached_embeds": self.input, "attention_mask": self.mask})
        return logits[0, blank * STACK:], embeds[0], silence

    def _push(self, chunk, probs, start, silence):
        n_cache, n_fifo = len(self.cache), len(self.fifo)
        fifo = np.concatenate((self.fifo, chunk))
        if len(fifo) > FIFO:
            pop = min(max(POP, len(fifo) - FIFO), len(fifo))
            fifo_probs = np.concatenate((probs[n_cache:n_cache + n_fifo],
                                         probs[start:start + len(chunk)]))
            stored = self.cache_probs if self.compressed else probs[:n_cache]
            cache = np.concatenate((self.cache, fifo[:pop]))
            cache_probs = np.concatenate((stored, fifo_probs[:pop]))
            fifo = fifo[pop:]
            if len(cache) > CACHE:
                cache, cache_probs = compress(cache, cache_probs, silence)
                self.compressed = True
            self.cache, self.cache_probs = cache, cache_probs
        self.fifo = fifo
