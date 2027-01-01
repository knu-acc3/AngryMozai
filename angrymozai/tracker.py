"""Память о каждом голосе: его чистая речь, сглаженная эмоция и график накала."""
from dataclasses import dataclass

import numpy as np

RATE = 16000
TONES = ("neutral", "angry", "positive", "enthusiasm", "sad", "fear", "surprise", "disgust", "amused", "tired")
WORDS = {
    "neutral": "спокойно",
    "angry": "сердито",
    "positive": "радостно",
    "enthusiasm": "восторг",
    "sad": "грустно",
    "fear": "испуганно",
    "surprise": "удивлённо",
    "disgust": "брезгливо",
    "amused": "смеётся",
    "tired": "устало",
}
# Близкие интонации решаются вместе: радость и восторг не должны проигрывать злости поодиночке.
GROUPS = tuple(tuple(TONES.index(t) for t in group) for group in (
    ("neutral",), ("angry",), ("positive", "enthusiasm", "amused"), ("sad", "tired"), ("fear",), ("surprise",), ("disgust",)))
ME = 0             # Номер собственного голоса.
COLUMN_S = 0.5     # Один столбик графика.
COLUMNS = 10
# Подобрано на сценках с голосами, которых нет ни в обучении, ни в итоговой проверке.
WINDOW_S = 3.0     # Сколько речи одного человека слышит модель.
MIN_SPEECH_S = 0.7
PAUSE_S = 0.8      # После такой паузы новая фраза оценивается без прежнего звука.
FORGET_S = 12.0    # После такой паузы забываем и прежнее слово.
DOUBT_S = 2.0      # Столько эмоция живёт без подтверждения, потом плашка возвращается к «спокойно».
CALM = 0.4         # «Спокойно» показываем охотнее эмоции: ошибиться в нём не так обидно.


@dataclass
class View:
    """Снимок голоса для чатбокса и окна."""
    number: int
    tone: str
    levels: tuple


class Voice:
    def __init__(self, number, certainty):
        self.number = number
        self.certainty = certainty
        self.audio = np.empty(0, np.float32)
        self.fresh = 0              # Новая речь с последней оценки, отсчёты.
        self.heard = float("-inf")
        self.columns = {}           # Номер столбика времени -> список значений.
        self.restart()

    def restart(self):
        self.probs = None
        self.level = None
        self.tone = None
        self.sure = float("-inf")   # Когда модель последний раз подтвердила слово.

    def hear(self, samples, now):
        """Речь, в которой этот голос звучит один."""
        if now - self.heard > PAUSE_S:
            self.audio = self.audio[:0]
        if now - self.heard > FORGET_S:
            self.restart()
        self.heard = now
        self.audio = np.concatenate((self.audio, samples))[-int(WINDOW_S * RATE):]
        self.fresh += len(samples)
        if self.level is not None:
            self._mark(now)

    def talk_over(self, now):
        """Голос активен, но звучит вместе с другим: держим плашку, эмоцию не трогаем."""
        self.heard = now

    def ready(self, step=0.2):
        return self.fresh >= step * RATE and len(self.audio) >= MIN_SPEECH_S * RATE

    def judge(self, probs, now):
        """Новая оценка модели по последним секундам речи."""
        self.fresh = 0
        probs = np.asarray(probs, np.float64)
        # Накал: насколько голос далёк от спокойного и усталого. Громкость не участвует.
        self.level = max(0.0, 1 - float(probs[0]) - float(probs[TONES.index("tired")]))
        weight = 0.6 + 0.3 * min(1.0, len(self.audio) / RATE / WINDOW_S)     # Короткой речи верим меньше.
        self.probs = probs if self.probs is None else self.probs + weight * (probs - self.probs)
        group = max(GROUPS, key=lambda g: self.probs[list(g)].sum())
        need = min(CALM, self.certainty) if group == GROUPS[0] else self.certainty
        if self.probs[list(group)].sum() >= need:
            self.tone, self.sure = TONES[max(group, key=lambda k: self.probs[k])], now
        elif now - self.sure > DOUBT_S:
            self.tone = TONES[0]        # Явной эмоции не слышно.
        self._mark(now)

    def _mark(self, now):
        # Небольшая высота у спокойной речи показывает, что человек сейчас говорит.
        self.columns.setdefault(int(now / COLUMN_S), []).append(0.12 + 0.88 * self.level)
        for key in [k for k in self.columns if k < now / COLUMN_S - COLUMNS - 1]:
            del self.columns[key]

    def view(self, now):
        last = int(now / COLUMN_S)
        return View(self.number, self.tone, tuple(float(np.mean(self.columns[k])) if k in self.columns else 0.0
                                                  for k in range(last - COLUMNS + 1, last + 1)))


class Room:
    """Все услышанные голоса и выбор тех, кого показать."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.voices = {}
        self.listener = None        # Кому ещё отдавать чистую речь: сбору фраз.

    def voice(self, number):
        if number not in self.voices:
            self.voices[number] = Voice(number, self.cfg.certainty)
        return self.voices[number]

    def hear(self, number, samples, now):
        """Чистая речь одного голоса."""
        self.voice(number).hear(samples, now)
        if self.listener:
            self.listener(number, samples, now)

    def forget_others(self):
        self.voices = {k: v for k, v in self.voices.items() if k == ME}

    def forget_me(self):
        self.voices.pop(ME, None)

    def shown(self, now):
        recent = [v for v in self.voices.values() if now - v.heard < self.cfg.hold_s and v.probs is not None]
        recent.sort(key=lambda v: v.heard, reverse=True)
        return [v.view(now) for v in sorted(recent[:self.cfg.voices], key=lambda v: v.number)]
