"""Проверка логики без видеокарты, игры и настоящего порта VRChat."""
import json
import os
from pathlib import Path
import socket
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from pythonosc.osc_message import OscMessage

from angrymozai import audio, speakers
from angrymozai.chatbox import LIMIT, ME, Chatbox, compose, graph
from angrymozai.config import Config, load_config
from angrymozai.engine import HOP, Engine, GameVoices
from angrymozai.features import DiarizerMel
from angrymozai.samples import Collector, counts, put, read, waiting
from angrymozai.tracker import RATE, TONES, Room, View
from angrymozai.world import WorldLog


def probs(tone, top=0.8):
    out = np.full(len(TONES), (1 - top) / (len(TONES) - 1))
    out[TONES.index(tone)] = top
    return out


def speech(seconds, level=0.1):
    return np.random.default_rng(0).standard_normal(int(seconds * RATE)).astype(np.float32) * level


class Settings(unittest.TestCase):
    def test_bad_values_are_rejected(self):
        for bad in ({"chatbox": "да"}, {"voices": 3}, {"update_s": 0.01}, {"source": "discord"},
                    {"certainty": float("nan")}, {"osc_port": 9000.5}):
            with self.assertRaises(ValueError, msg=bad):
                Config(**bad)

    def test_round_trip_and_unknown_key(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            self.assertEqual(load_config(path), Config())
            Config(update_s=0.1, microphone="Микрофон").save(path)
            self.assertEqual(load_config(path).microphone, "Микрофон")
            path.write_text(json.dumps({"min_margin": 1, "voices": 9, "update_s": 1}), encoding="utf-8")
            self.assertEqual(load_config(path), Config(update_s=1.0))
            path.write_text("{не json", encoding="utf-8")
            self.assertEqual(load_config(path), Config())


class Tracking(unittest.TestCase):
    def setUp(self):
        self.room = Room(Config(voices=2, hold_s=4))

    def say(self, number, tone, start, seconds=2.0, top=0.8):
        voice, now = self.room.voice(number), start
        while now < start + seconds - 1e-6:
            voice.hear(speech(0.24), now)
            if voice.ready():
                voice.judge(probs(tone, top), now)
            now += 0.24
        return now

    def test_label_survives_pause_between_phrases(self):
        """Прежняя версия гасила плашку в начале каждой новой фразы."""
        now = 0
        for _ in range(4):
            now = self.say(1, "angry", now, 1.5) + 0.7
            views = self.room.shown(now)
            self.assertEqual([v.tone for v in views], ["angry"])

    def test_single_spike_does_not_change_label(self):
        now = self.say(1, "neutral", 0)
        voice = self.room.voice(1)
        voice.hear(speech(0.24), now)
        voice.judge(probs("angry", 0.7), now)
        self.assertEqual(voice.tone, "neutral")
        self.say(1, "angry", now + 0.24)
        self.assertEqual(voice.tone, "angry")

    def test_people_are_independent(self):
        self.say(1, "angry", 0)
        self.say(2, "sad", 2)
        self.assertEqual([(v.number, v.tone) for v in self.room.shown(4)], [(1, "angry"), (2, "sad")])

    def test_only_latest_voices_are_shown(self):
        self.say(1, "angry", 0)
        self.say(2, "sad", 1)
        now = self.say(3, "neutral", 2)
        self.assertEqual([v.number for v in self.room.shown(now)], [2, 3])
        self.room.cfg.voices = 1
        self.assertEqual([v.number for v in self.room.shown(now)], [3])

    def test_card_expires(self):
        now = self.say(1, "sad", 0)
        self.assertTrue(self.room.shown(now + 3))
        self.assertFalse(self.room.shown(now + 5))

    def test_unsure_model_shows_calm_at_once(self):
        now = self.say(1, "angry", 0, 1, top=0.3)
        self.assertEqual([v.tone for v in self.room.shown(now)], ["neutral"])

    def test_emotion_turns_calm_when_model_starts_to_doubt(self):
        now = self.say(1, "angry", 0)
        now = self.say(1, "sad", now, 1.2, top=0.3)
        self.assertEqual(self.room.voice(1).tone, "angry")
        self.say(1, "sad", now, 3, top=0.3)
        self.assertEqual(self.room.voice(1).tone, "neutral")

    def test_close_tones_do_not_lose_to_anger_one_by_one(self):
        voice, mixed = Room(Config(certainty=0.6)).voice(1), np.zeros(len(TONES))
        for tone, share in (("angry", 0.36), ("positive", 0.3), ("enthusiasm", 0.34)):
            mixed[TONES.index(tone)] = share
        voice.hear(speech(1), 0)
        voice.judge(mixed, 0)
        self.assertEqual(voice.tone, "enthusiasm")

    def test_calm_needs_less_certainty_than_emotion(self):
        for number, tone in ((1, "neutral"), (2, "sad")):
            now = self.say(number, "angry", 0)
            self.say(number, tone, now, 1.2, top=0.5)
        self.assertEqual((self.room.voice(1).tone, self.room.voice(2).tone), ("neutral", "angry"))

    def test_loudness_does_not_move_the_graph(self):
        for number, level in ((1, 0.005), (2, 0.5)):
            voice = self.room.voice(number)
            for i in range(8):
                voice.hear(speech(0.24, level), i * 0.24)
                if voice.ready():
                    voice.judge(probs("angry"), i * 0.24)
        quiet, loud = self.room.shown(2)
        self.assertEqual((quiet.levels, quiet.tone), (loud.levels, loud.tone))

    def test_overlap_keeps_card_without_audio(self):
        now = self.say(1, "sad", 0)
        voice = self.room.voice(1)
        size = voice.fresh
        voice.talk_over(now + 3)
        self.assertEqual(voice.fresh, size)
        self.assertTrue(self.room.shown(now + 5))


class FakeDiarizer:
    """Отдаёт заранее заданную активность голосов."""

    def __init__(self, active):
        self.active = active

    def reset(self):
        pass

    def feed(self, chunk):
        count = len(chunk) // HOP
        out, self.active = self.active[:count], self.active[count:]
        yield out


class Splitting(unittest.TestCase):
    def test_overlapped_speech_never_reaches_emotion(self):
        active = np.zeros((72, 8), np.float32)
        active[:48, 0] = 1
        active[24:, 1] = 1              # Кадры 24–47 звучат оба голоса.
        room = Room(Config())
        with patch("angrymozai.engine.Diarizer", lambda _: FakeDiarizer(active)):
            game = GameVoices(None, room)
        signal = np.repeat(np.arange(72, dtype=np.float32), HOP) / 100
        for i in range(3):
            game.feed(signal[i * 24 * HOP:(i + 1) * 24 * HOP], i * 0.24)
        self.assertEqual(set(np.unique(room.voice(1).audio * 100).round()), set(range(24)))
        self.assertEqual(set(np.unique(room.voice(2).audio * 100).round()), set(range(48, 72)))


    def test_full_memory_is_cleared_in_first_pause(self):
        active = np.zeros((24 * 12, 8), np.float32)
        for k in range(7):
            active[24 * k:24 * (k + 1), k] = 1
        room = Room(Config())
        with patch("angrymozai.engine.Diarizer", lambda _: FakeDiarizer(active)):
            game = GameVoices(None, room)
        for i in range(12):
            game.feed(np.zeros(24 * HOP, np.float32), i * 0.24)
            if i == 6:
                self.assertEqual(len(room.voices), 7)
        self.assertEqual((len(room.voices), int(game.used.sum())), (0, 0))


class FakeEngine(Engine):
    """Настоящая логика восстановления, вместо моделей заглушки."""

    def __init__(self, broken=(), **settings):
        self.events, self.loads, self.broken = [], [], list(broken)
        super().__init__(Config(**settings), self.events.append, lambda _: None, sources=False)

    def load(self, device):
        self.loads.append(device)
        if self.broken and self.broken[0] == device:
            self.broken.pop(0)
            raise RuntimeError("CUDA out of memory")
        self.game = self.mic = Mock()
        self.game.feed.side_effect = lambda audio, now: self.room.voice(1).hear(audio, now)
        self.emotion = Mock()
        self.emotion.predict.return_value = probs("sad")
        self.device = device


class Recovery(unittest.TestCase):
    def running(self, engine):
        engine.start()
        self.addCleanup(engine.stop)
        return engine

    def until(self, check, seconds=4):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if check():
                return True
            time.sleep(0.01)
        return False

    def talk(self, engine):
        for _ in range(4):
            engine.deliver("others", speech(0.25))
            time.sleep(0.03)

    def test_busy_gpu_falls_back_and_returns(self):
        with patch("angrymozai.engine.RETRY_S", (0.3,)):
            engine = self.running(FakeEngine(broken=["gpu"]))
            self.assertTrue(self.until(lambda: engine.loads == ["gpu", "cpu", "gpu"]))
            self.assertEqual(engine.device, "gpu")
            self.talk(engine)
            self.assertTrue(self.until(lambda: engine.views and engine.views[0].tone == "sad"))

    def test_failed_retry_keeps_working_cpu(self):
        with patch("angrymozai.engine.RETRY_S", (0.2,)):
            engine = self.running(FakeEngine(broken=["gpu", "gpu"]))
            self.assertTrue(self.until(lambda: len(engine.loads) == 4))
            self.assertEqual(engine.loads, ["gpu", "cpu", "gpu", "gpu"])

    def test_error_on_cpu_reloads_models(self):
        engine = self.running(FakeEngine(device="cpu"))
        self.assertTrue(self.until(lambda: engine.device == "cpu"))
        engine.emotion.predict.side_effect = RuntimeError("сбой")
        self.talk(engine)
        self.assertTrue(self.until(lambda: engine.loads == ["cpu", "cpu"]))
        self.talk(engine)
        self.assertTrue(self.until(lambda: engine.views))

    def test_error_in_the_middle_is_survived(self):
        engine = self.running(FakeEngine())
        self.assertTrue(self.until(lambda: engine.device == "gpu"))
        engine.emotion.predict.side_effect = RuntimeError("драйвер перезапущен")
        self.talk(engine)
        self.assertTrue(self.until(lambda: engine.loads == ["gpu", "gpu"]))
        self.assertIn({"type": "recovering"}, engine.events)
        self.talk(engine)
        self.assertTrue(self.until(lambda: engine.views))
        self.assertTrue(engine.thread.is_alive())
        self.assertNotIn({"type": "fatal"}, engine.events)

    def test_broken_samples_do_not_reach_models(self):
        engine = FakeEngine()
        engine.load("gpu")
        engine.process("others", np.array([np.nan, np.inf, 9.0, 0.5] * 4000, np.float32), 1.0)
        heard = engine.emotion.predict.call_args.args[0]
        self.assertTrue(np.isfinite(heard).all())
        self.assertLessEqual(np.abs(heard).max(), 4)

    def test_backlog_is_dropped(self):
        engine = FakeEngine()
        engine.deliver("others", speech(5))
        self.assertEqual(len(engine._take("others")), RATE // 2)

    def test_closed_game_forgets_people(self):
        engine = FakeEngine()
        engine._status("others", "waiting")
        self.assertTrue(engine.forget_flag)


class Phrases(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.events = Path(folder.name), []
        self.room = Room(Config())
        self.collector = Collector(self.events.append, self.folder, limit=3)
        self.room.listener = self.collector.hear

    def say(self, number, start, seconds, level=0.1):
        for k in range(int(seconds / 0.25)):
            self.room.hear(number, speech(0.25, level), start + k * 0.25)
            self.collector.finish(start + k * 0.25, self.room.voices)
        self.collector.finish(start + seconds + 1, self.room.voices)

    def test_nothing_is_saved_until_enabled(self):
        self.assertFalse(Engine(Config(), lambda _: None, sources=False).collector.on)
        self.say(1, 0, 3)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_phrases_are_separate_and_audible(self):
        self.collector.on = True
        self.say(1, 0, 2, level=1e-3)
        self.say(2, 10, 0.5)                # Слишком коротко.
        self.say(2, 20, 3)
        files = waiting(self.folder)
        self.assertEqual([round(len(read(f)) / RATE, 2) for f in files], [2.0, 3.0])
        self.assertAlmostEqual(np.abs(read(files[0])).max(), 0.7, places=2)
        put(files[0], "sad", self.folder)
        self.assertEqual((len(waiting(self.folder)), counts(self.folder)["sad"]), (1, 1))

    def test_long_speech_is_cut_and_switching_off_drops_the_rest(self):
        self.collector.on = True
        self.say(1, 0, 9)
        self.assertEqual(len(waiting(self.folder)), 2)
        self.room.hear(1, speech(2), 50)
        self.collector.on = False
        self.collector.finish(50, self.room.voices)
        self.collector.on = True
        self.collector.finish(60, self.room.voices)
        self.assertEqual(len(waiting(self.folder)), 2)

    def test_full_folder_stops_collecting(self):
        self.collector.on = True
        for k in range(4):
            self.say(1, k * 10, 2)
        self.assertEqual((len(waiting(self.folder)), self.collector.on), (3, False))
        self.assertEqual([e["type"] for e in self.events], ["collect_off"])

    def test_rare_guesses_are_not_last(self):
        (self.folder / "new").mkdir()
        for name in ("1_1_neutral", "2_1_neutral", "3_1_neutral", "4_1_angry"):
            (self.folder / "new" / f"{name}.wav").touch()
        self.assertEqual([p.stem[0] for p in waiting(self.folder)], ["1", "4", "2", "3"])


class SpeakerCache(unittest.TestCase):
    def test_compression_keeps_every_speaker(self):
        rng = np.random.default_rng(0)
        count = speakers.CACHE + 222
        who = rng.integers(0, 3, count)
        activity = np.full((count, 8), 0.02, np.float32)
        activity[np.arange(count), who] = 0.95
        embeds = np.zeros((count, 512), np.float32)
        embeds[:, 0] = who + 1
        kept, scores = speakers.compress(embeds, activity, np.full(512, -1, np.float32))
        self.assertEqual(kept.shape, (speakers.CACHE, 512))
        for index in range(3):
            self.assertGreater((kept[:, 0] == index + 1).sum(), 30)
        self.assertEqual(scores.shape, (speakers.CACHE, 8))

    def test_stream_chunks_do_not_change_features(self):
        signal = speech(1.0)
        whole = DiarizerMel().feed(signal)
        mel, parts = DiarizerMel(), []
        for i in range(0, len(signal), 333):
            parts.append(mel.feed(signal[i:i + 333]))
        np.testing.assert_allclose(np.concatenate(parts), whole, atol=1e-3)


class Capture(unittest.TestCase):
    @patch("angrymozai.audio.psutil.process_iter")
    def test_only_exact_process(self, processes):
        other, game = Mock(info={"name": "VRChatHelper.exe"}), Mock(info={"name": "VRCHAT.EXE"})
        processes.return_value = [other]
        self.assertIsNone(audio.find_vrchat())
        processes.return_value = [other, game]
        self.assertIs(audio.find_vrchat(), game)

    def test_game_failure_does_not_open_another_source(self):
        import capture_system_or_process_audio as cspa
        with patch.object(cspa, "process", return_value="игра") as select, \
                patch.object(cspa, "capture", side_effect=OSError) as capture:
            with self.assertRaises(OSError):
                next(audio.game_audio(Mock(pid=7), Mock(is_set=lambda: False)))
            select.assert_called_once_with(7, scope="tree", on_root_exit="stop")
            self.assertEqual([c.args for c in capture.call_args_list], [("игра",)])

    def test_missing_microphone_uses_system_one(self):
        import capture_system_or_process_audio as cspa
        with patch("angrymozai.audio.microphones", return_value={}), \
                patch.object(cspa, "microphone", return_value="системный"), \
                patch.object(cspa, "capture", side_effect=OSError) as capture:
            with self.assertRaises(OSError):
                next(audio.mic_audio("Отключённый", Mock(is_set=lambda: False)))
            self.assertEqual(capture.call_args.args, ("системный",))

    def test_silent_stream_is_reopened(self):
        import capture_system_or_process_audio as cspa
        clock = iter(range(0, 1000, 3))
        with patch.object(cspa, "capture") as capture, patch("angrymozai.audio.time.monotonic", lambda: next(clock)):
            capture.return_value.__enter__.return_value.read.return_value = Mock(failure=None, blocks=[])
            with self.assertRaisesRegex(OSError, "перестал"):
                next(audio._read("игра", Mock(is_set=lambda: False)))


class Worlds(unittest.TestCase):
    JOIN = "2027.01.01 10:00:00 Debug      -  [Behaviour] Joining wrld_1:2~private\n"
    TALK = "2027.01.01 10:00:01 Debug      -  [Behaviour] OnPlayerJoined Joining (usr_1)\n"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.now = Path(folder.name), 0
        self.log = WorldLog(self.folder, lambda: self.now)

    def write(self, text, name="output_log_2027-01-01_10-00-00.txt"):
        with (self.folder / name).open("ab") as file:
            file.write(text.encode())

    def changed(self):
        self.now += 1
        return self.log.changed()

    def test_only_new_transitions_count(self):
        self.write(self.JOIN + self.TALK)
        self.assertFalse(self.changed())            # Мир, в котором программу запустили.
        self.write(self.TALK)
        self.assertFalse(self.changed())
        self.write(self.JOIN)
        self.assertFalse(self.log.changed())        # Чаще раза в секунду файл не трогаем.
        self.assertEqual([self.changed(), self.changed()], [True, False])

    def test_half_written_line_and_restarted_game(self):
        self.write("")
        self.assertFalse(self.changed())
        self.write(self.JOIN[:60])
        self.assertFalse(self.changed())
        self.write(self.JOIN[60:])
        self.assertTrue(self.changed())
        self.write(self.JOIN, "output_log_2027-01-01_12-00-00.txt")
        self.assertEqual([self.changed(), self.changed()], [True, False])

    def test_engine_forgets_people_in_new_world(self):
        engine = FakeEngine()
        engine.load("gpu")
        engine.live, engine.world = True, Mock()
        for moved in (False, True):
            engine.world.changed.return_value = moved
            engine.room.voice(1)
            engine._cycle()
            self.assertEqual(len(engine.room.voices), 0 if moved else 1)

    def test_no_log_is_fine(self):
        self.assertFalse(self.changed())
        self.assertFalse(WorldLog(self.folder / "нет").changed())


class Osc(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.port = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.port.bind(("127.0.0.1", 0))
        self.port.settimeout(0.08)
        self.addCleanup(self.port.close)
        self.cfg = Config(osc_port=self.port.getsockname()[1], update_s=0.5)
        self.chat = Chatbox(self.cfg, lambda: self.now)
        self.addCleanup(self.chat.close)

    def got(self):
        message = OscMessage(self.port.recvfrom(2048)[0])
        self.assertEqual((message.address, message.params[1:]), ("/chatbox/input", [True, False]))
        return message.params[0]

    def nothing(self):
        self.assertRaises(TimeoutError, self.port.recvfrom, 2048)

    def view(self, tone="angry", level=0.5, number=1):
        return View(number, tone, (level,) * 10)

    def test_text_fits_and_has_graph(self):
        text = compose([self.view(), self.view("enthusiasm", 1.0, ME)], "graph")
        self.assertEqual(text.split("\n"), ["① сердито", "▅" * 10, "я восторг", "█" * 10])
        self.assertLessEqual(len(text), LIMIT)
        self.assertEqual(graph((0, 1, 5, -1)), "▁██▁")
        self.assertEqual(compose([self.view("neutral")], "text"), "① спокойно")

    def test_interval_and_latest_state(self):
        self.chat.tick([self.view(level=0.1)])
        self.got()
        self.now += 0.3
        self.chat.tick([self.view(level=0.9)])
        self.nothing()
        self.now += 0.3
        self.chat.tick([self.view(level=0.6)])
        self.assertIn("▅", self.got())
        self.cfg.update_s = 0.1
        self.now += 0.15
        self.chat.tick([self.view(level=0.9)])
        self.assertIn("█", self.got())

    def test_repeat_and_clear(self):
        self.chat.tick([self.view()])
        first = self.got()
        self.now += 1
        self.chat.tick([self.view()])
        self.nothing()
        self.now += 2.1
        self.chat.tick([self.view()])
        self.assertEqual(self.got(), first)
        self.now += 1
        self.chat.tick([])
        self.assertEqual(self.got(), "")
        self.now += 9
        self.chat.tick([])
        self.nothing()

    def test_switch_off_clears_once(self):
        self.chat.tick([self.view()])
        self.got()
        self.cfg.chatbox = False
        self.now += 1
        self.chat.tick([self.view()])
        self.assertEqual(self.got(), "")
        self.now += 1
        self.chat.tick([self.view("sad")])
        self.nothing()


class Window(unittest.TestCase):
    def test_settings_apply_live(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QPushButton
        from angrymozai.ui import MainWindow
        self.app = QApplication.instance() or QApplication([])
        cfg, seen = Config(), []
        window = MainWindow(cfg, ["Гарнитура"])
        window.changed.connect(seen.append)
        window.speed.setValue(1)
        self.assertEqual(cfg.update_s, 0.1)
        for button in window.findChildren(QPushButton):
            if button.text() in ("Я", "Один", "Слова"):
                button.click()
        self.assertEqual((cfg.source, cfg.voices, cfg.style), ("me", 1, "text"))
        self.assertFalse(window.cards[1].isVisibleTo(window))
        self.assertTrue(window.mic.isVisibleTo(window))
        window.mic.setCurrentIndex(1)
        self.assertEqual(cfg.microphone, "Гарнитура")
        window.toggle.click()
        self.assertFalse(cfg.chatbox)
        self.assertEqual(seen, ["update_s", "source", "voices", "style", "microphone", "chatbox"])

    def test_marking_by_keyboard(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
        from angrymozai import marking
        self.app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as name, patch.object(marking, "play") as play, \
                patch.object(marking, "silence"):
            folder = Path(name)
            (folder / "new").mkdir()
            for k in range(3):
                (folder / "new" / f"{k}_1_neutral.wav").touch()
            window = marking.MarkWindow(folder)
            window.show()
            QTest.keyClick(window, Qt.Key.Key_2)
            self.assertEqual(counts(folder)["angry"], 1)
            QTest.keyClick(window, Qt.Key.Key_Z)
            self.assertEqual((counts(folder)["angry"], len(waiting(folder)), window.path.stem), (0, 3, "0_1_neutral"))
            QTest.keyClick(window, Qt.Key.Key_Delete)
            QTest.keyClick(window, Qt.Key.Key_5)
            QTest.keyClick(window, Qt.Key.Key_1)
            self.assertEqual((len(waiting(folder)), window.path, sum(counts(folder).values())), (0, None, 2))
            QTest.keyClick(window, Qt.Key.Key_3)        # Размечать нечего.
            QTest.keyClick(window, Qt.Key.Key_Space)
            self.assertEqual(play.call_count, 5)
            window.close()

    def test_collecting_needs_consent(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from angrymozai import app
        from angrymozai.ui import MainWindow
        self.app = QApplication.instance() or QApplication([])
        cfg = Config(chatbox=False)
        window = MainWindow(cfg)
        with patch.object(app, "Engine", lambda c, emit, log, sources: FakeEngine()):
            control = app.Controller(cfg, window, lambda _: None, preview=True, sources=False)
        self.addCleanup(control.shutdown)
        for answer in (False, True):
            with patch.object(app, "ask_consent", return_value=answer):
                window.recorder.setChecked(True)
            self.assertEqual((control.engine.collector.on, window.recorder.isChecked()), (answer, answer))
        control.on_event({"type": "collect_off", "reason": "диск полон"})
        self.assertEqual((control.engine.collector.on, window.recorder.isChecked()), (False, False))
        self.assertEqual(window.note.text(), "диск полон")
        control.tick()
        self.assertEqual(window.note.text(), "диск полон")      # Без ошибки отправки чужое сообщение не трогаем.
        for error, note in (("нет сети", "OSC не отправляется: нет сети"), (None, "")):
            control.chat.error = error
            control.tick()
            self.assertEqual(window.note.text(), note)


if __name__ == "__main__":
    unittest.main()
