"""Анализ звука в отдельном потоке: кто говорит, с какой интонацией, что показать.

Обычный режим считает на видеокарте и различает людей. Если видеокарта отказала или ей не
хватило памяти, включается упрощённый режим на процессоре: один общий голос. Затем программа
сама пробует вернуться на видеокарту.
"""
from collections import deque
import gc
import threading
import time
import traceback

import numpy as np

from .audio import RATE, Source
from .config import MODELS
from .emotion import Emotion, open_session
from .samples import Collector
from .speakers import VOICES, Diarizer
from .tracker import ME, Room
from .world import WorldLog

HOP = 160                   # 10 мс.
ON, QUIET = 0.5, 0.35       # Голос слышен / остальные молчат.
BACKLOG_S = 1.5             # Больше отставать нельзя: старый звук выбрасываем.
FRESH_START_S = 45          # Тишина, после которой забываем прежних собеседников.
CROWDED = VOICES - 1        # Когда мест в памяти почти нет, забываем всех в первую же паузу.
RETRY_S = (30, 60, 120, 300)        # Через сколько снова пробовать видеокарту.


class GameVoices:
    """Делит звук игры на чистую речь отдельных людей."""

    def __init__(self, session, room):
        self.room = room
        self.diarizer = Diarizer(session)
        self.reset()

    def reset(self):
        self.diarizer.reset()
        self.audio = np.empty(0, np.float32)
        self.last_speech = None
        self.used = np.zeros(VOICES, bool)

    def feed(self, chunk, now):
        self.audio = np.concatenate((self.audio, chunk))
        for probs in list(self.diarizer.feed(chunk)):
            block, self.audio = self.audio[:len(probs) * HOP], self.audio[len(probs) * HOP:]
            self._split(probs, block, now)

    def _split(self, probs, block, now):
        active = probs > ON
        if active.any():
            self.last_speech = now
            self.used |= active.any(axis=0)
        elif self.last_speech is not None:
            pause = now - self.last_speech
            if (pause > FRESH_START_S and self.used.sum() > 2) or (pause > 1 and self.used.sum() >= CROWDED):
                self.reset()
                self.room.forget_others()
                return
        for index in np.flatnonzero(active.any(axis=0)):
            others = np.delete(probs, index, axis=1).max(axis=1)
            solo = active[:, index] & (others < QUIET)
            voice = self.room.voice(int(index) + 1)
            if solo.sum() >= 3:
                samples = block.reshape(-1, HOP)[solo[:len(block) // HOP]].ravel()
                self.room.hear(voice.number, samples, now)
            elif voice.probs is not None:
                voice.talk_over(now)


class PlainVoice:
    """Один голос без разделения: детектор речи Silero на процессоре."""

    FRAME = 512

    def __init__(self, session, room, number):
        self.session, self.room, self.number = session, room, number
        self.reset()

    def reset(self):
        self.audio = np.empty(0, np.float32)
        self.context = np.zeros(64, np.float32)
        self.state = np.zeros((2, 1, 128), np.float32)
        self.pending = []

    def feed(self, chunk, now):
        self.audio = np.concatenate((self.audio, chunk))
        while len(self.audio) >= self.FRAME:
            frame, self.audio = self.audio[:self.FRAME], self.audio[self.FRAME:]
            out, self.state = self.session.run(None, {
                "input": np.concatenate((self.context, frame))[None],
                "state": self.state, "sr": np.array(RATE, np.int64)})
            self.context = frame[-64:]
            if out[0, 0] > ON:
                self.pending.append(frame)
            if len(self.pending) >= 4:
                self.room.hear(self.number, np.concatenate(self.pending), now)
                self.pending = []


class Engine:
    def __init__(self, cfg, on_event, log=print, sources=True):
        self.cfg, self.emit, self.log = cfg, on_event, log
        self.stop_event = threading.Event()
        self.wake = threading.Event()
        self.lock = threading.Lock()
        self.inbox = {"others": deque(), "me": deque()}
        self.sources = {}
        self.live = sources
        self.forget_flag = self.sources_flag = False
        self.room = Room(cfg)
        self.collector = Collector(on_event)
        self.room.listener = self.collector.hear
        self.world = WorldLog()
        self.views = []           # Готовый снимок для окна и чатбокса.
        self.cost = deque(maxlen=50)
        self.device = None
        self.failures = 0
        self.failed_at = float("-inf")
        self.retry_at = None
        self.thread = threading.Thread(target=self._run, name="analysis", daemon=True)

    # Вызывается из окна.

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.wake.set()
        self.thread.join(timeout=5)

    def forget(self):
        """Забыть услышанных людей и начать счёт голосов заново."""
        self.forget_flag = True
        self.wake.set()

    def change_sources(self):
        """Настройка источника изменилась: поток анализа переключит захват сам."""
        self.sources_flag = True
        self.wake.set()

    # Вызывается из потоков захвата.

    def deliver(self, kind, chunk):
        with self.lock:
            self.inbox[kind].append(chunk)
        self.wake.set()

    def _status(self, kind, state):
        if kind == "others" and state == "waiting":
            self.forget_flag = True         # Игра закрыта: в следующий раз компания будет другой.
        self.emit({"type": "source", "kind": kind, "state": state})

    # Поток анализа.

    def load(self, device):
        """Загружает модели целиком на одно устройство. Ошибка видеокарты выходит наружу."""
        if self.device != "cpu":    # Рабочий процессорный режим не трогаем, пока видеокарта не готова.
            self.game = self.mic = self.emotion = None
            gc.collect()            # Прежние сессии обязаны вернуть видеопамять до загрузки новых.
        vad = open_session(MODELS / "vad" / "silero_vad.onnx", "cpu", threads=1)
        emotion = Emotion(device)
        emotion.warmup()
        if device == "gpu":
            game = GameVoices(open_session(MODELS / "speakers" / "model.onnx", "gpu"), self.room)
            # Первый запуск компилирует ядра видеокарты: делаем это до начала захвата.
            for _ in game.diarizer.feed(np.zeros(RATE, np.float32)):
                pass
            game.reset()
        else:
            game = PlainVoice(vad, self.room, 1)
        self.emotion, self.game, self.mic = emotion, game, PlainVoice(vad, self.room, ME)
        self.room.forget_others()
        self.device = device
        self.emit({"type": "ready", "device": device})

    def start_models(self):
        """Видеокарта, а при любой её ошибке процессор с повторной попыткой позже."""
        self.retry_at = None
        if self.cfg.device == "gpu":
            try:
                self.load("gpu")
                return
            except Exception as exc:  # noqa: BLE001
                self.log(f"[модели] видеокарта недоступна: {str(exc)[:300]}")
                self.retry_at = time.monotonic() + RETRY_S[min(self.failures, len(RETRY_S) - 1)]
                self.failures += 1
                if self.device == "cpu":
                    return
        self.load("cpu")

    def _recover(self):
        """Ошибка посреди работы: нехватка видеопамяти, сброс драйвера, выход из сна."""
        now = time.monotonic()
        self.failures = self.failures + 1 if now - self.failed_at < 600 else 1
        self.failed_at = now
        self.emit({"type": "recovering"})
        self.stop_event.wait(1)
        if self.failures > 8 and self.device == "cpu":
            raise RuntimeError("Расчёт не удаётся и на процессоре")
        self.device = None          # Прежние модели считаем испорченными.
        if self.failures <= 2:
            self.start_models()
        else:
            self.load("cpu")
            if self.cfg.device == "gpu":
                self.retry_at = now + RETRY_S[min(self.failures - 2, len(RETRY_S) - 1)]

    def _apply_sources(self):
        wanted = {"others": ("others",), "me": ("me",), "all": ("others", "me")}[self.cfg.source]
        for kind in list(self.sources):
            changed = kind == "me" and self.sources[kind].microphone != self.cfg.microphone
            if kind not in wanted or changed:
                self.sources.pop(kind).stop()
                if kind == "me":
                    self.room.forget_me()
                else:
                    self._forget_now()
        for kind in wanted:
            if kind not in self.sources and self.live:
                self.sources[kind] = Source(kind, self.deliver, self._status, self.log, self.cfg.microphone)

    def _forget_now(self):
        self.game.reset()
        self.room.forget_others()

    def _take(self, kind):
        with self.lock:
            chunks = list(self.inbox[kind])
            self.inbox[kind].clear()
        if not chunks:
            return None
        audio = np.concatenate(chunks)
        if len(audio) > BACKLOG_S * RATE:
            self.log(f"[анализ] отставание {len(audio) / RATE:.1f} с, старый звук пропущен")
            audio = audio[-int(0.5 * RATE):]
        return audio

    def process(self, kind, audio, now):
        """Один кусок звука. Отдельный вход нужен и для проверок без захвата."""
        started = time.perf_counter()
        # Битые отсчёты драйвера не должны испортить память моделей.
        audio = np.clip(np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0), -4, 4)
        (self.game if kind == "others" else self.mic).feed(audio, now)
        step = 0.2 if self.device == "gpu" else 0.5
        for voice in list(self.room.voices.values()):
            if voice.ready(step):
                voice.judge(self.emotion.predict(voice.audio), now)
        self.cost.append(1000 * (time.perf_counter() - started))

    def _cycle(self):
        if self.retry_at and time.monotonic() > self.retry_at:
            self.start_models()
        if self.sources_flag:
            self.sources_flag = False
            self._apply_sources()
        if (self.live and self.world.changed()) or self.forget_flag:
            self.forget_flag = False
            self._forget_now()
        for kind in ("others", "me"):
            audio = self._take(kind)
            if audio is not None:
                self.process(kind, audio, time.monotonic())
        self.views = self.room.shown(time.monotonic())
        self.collector.finish(time.monotonic(), self.room.voices)

    def _run(self):
        try:
            self.start_models()
            self.sources_flag = True
            while not self.stop_event.is_set():
                self.wake.wait(0.1)
                self.wake.clear()
                try:
                    self._cycle()
                except Exception:  # noqa: BLE001
                    self.log("[анализ] " + traceback.format_exc())
                    self._recover()
        except Exception:  # noqa: BLE001
            self.log("[анализ] " + traceback.format_exc())
            self.emit({"type": "fatal"})
        finally:
            self.views = []
            for source in self.sources.values():
                source.stop()
