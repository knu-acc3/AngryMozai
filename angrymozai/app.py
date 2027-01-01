"""Сборка программы: анализ, окно и отправка в чатбокс."""
import argparse
import logging
from logging.handlers import RotatingFileHandler
import sys

from PySide6.QtCore import QLockFile, QObject, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from .audio import microphones
from .chatbox import Chatbox
from .config import LOGS, load_config
from .engine import Engine
from .marking import MarkWindow
from .samples import waiting
from .ui import ICON, MainWindow, ask_consent

STATES = {
    ("others", "waiting"): "Жду запуска VRChat",
    ("others", "listening"): "Слушаю VRChat",
    ("others", "error"): "Нет звука VRChat, пробую снова",
    ("me", "listening"): "Слушаю микрофон",
    ("me", "error"): "Микрофон недоступен",
}


def make_logger():
    LOGS.mkdir(exist_ok=True)
    log = logging.getLogger("angrymozai")
    log.setLevel(logging.INFO)
    if not log.handlers:
        handler = RotatingFileHandler(LOGS / "status.log", maxBytes=300_000, backupCount=1, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
    return log.info


class Controller(QObject):
    event = Signal(dict)

    def __init__(self, cfg, window, log, preview=False, sources=True):
        super().__init__()
        self.cfg, self.window, self.log, self.preview = cfg, window, log, preview
        self.chat = Chatbox(cfg)
        self.states = {}
        self.device = None
        self.trouble = None         # Последняя ошибка отправки, уже показанная в окне.
        self.marks = None           # Окно разметки, создаётся по первому нажатию.
        self.engine = Engine(cfg, self.event.emit, log, sources)
        self.event.connect(self.on_event)
        window.changed.connect(self.on_setting)
        window.forget.connect(self.engine.forget)
        window.collect.connect(self.on_collect)
        window.mark.connect(self.on_mark)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        self.slow = QTimer(self)
        self.slow.timeout.connect(self.count_phrases)
        self.slow.start(1000)
        self.count_phrases()
        self.engine.start()

    def on_setting(self, name):
        if name in ("source", "microphone"):
            self.states.clear()
            self.engine.change_sources()
        if not self.preview:
            self.cfg.save()

    def on_collect(self, on):
        if on and not ask_consent(self.window):
            self.window.recorder.setChecked(False)
            return
        self.engine.collector.on = on
        if on:
            self.window.note.setText("")
        self.show_status()

    def on_mark(self):
        if self.marks is None:
            self.marks = MarkWindow()
        self.marks.show()
        self.marks.raise_()
        self.marks.activateWindow()

    def count_phrases(self):
        self.window.show_waiting(len(waiting()))
        if self.marks and self.marks.isVisible():
            self.marks.refresh()

    def on_event(self, event):
        if event["type"] == "ready":
            self.device = event["device"]
            slow = self.device == "cpu" and self.cfg.device == "gpu"
            self.window.note.setText("Видеокарта занята или недоступна. Пока считаю на процессоре и не различаю "
                                     "людей, скоро попробую снова." if slow else "")
        elif event["type"] == "recovering":
            self.window.status.setText("Перезапускаю модели")
            return
        elif event["type"] == "fatal":
            self.device = None
            self.window.status.setText("Ошибка анализа, см. logs/status.log")
            return
        elif event["type"] == "collect_off":
            self.window.recorder.setChecked(False)
            self.window.note.setText(event["reason"])
        elif event["type"] == "source":
            if event["state"] == "off":
                self.states.pop(event["kind"], None)
            else:
                self.states[event["kind"]] = STATES[event["kind"], event["state"]]
        self.show_status()

    def show_status(self):
        if self.device:
            parts = [self.states[k] for k in sorted(self.states, reverse=True)] or ["Запускаю звук"]
            self.window.status.setText("  ·  ".join(parts + ["сохраняю фразы"] * self.engine.collector.on))

    def tick(self):
        views = self.engine.views
        self.window.show_state(views)
        self.chat.tick(views)
        if self.chat.error != self.trouble:
            self.trouble = self.chat.error
            self.window.note.setText(f"OSC не отправляется: {self.trouble}" if self.trouble else "")

    def shutdown(self):
        self.timer.stop()
        self.slow.stop()
        if self.marks:
            self.marks.close()
        self.chat.close()
        self.engine.stop()


def main():
    parser = argparse.ArgumentParser(description="Интонация собеседников в чатбоксе VRChat")
    parser.add_argument("--preview", action="store_true", help="ничего не отправлять в VRChat")
    args = parser.parse_args()
    cfg = load_config()
    if args.preview:
        cfg.chatbox = False
    app = QApplication(sys.argv)
    app.setApplicationName("AngryMozai")
    app.setWindowIcon(QIcon(str(ICON)))
    LOGS.mkdir(exist_ok=True)
    lock = QLockFile(str(LOGS / "app.lock"))
    if not lock.tryLock(0):
        QMessageBox.information(None, "AngryMozai", "Программа уже запущена.")
        return
    log = make_logger()
    try:
        names = list(microphones())
    except Exception as exc:  # noqa: BLE001 — без списка микрофонов программа работает.
        log(f"[микрофон] {exc}")
        names = []
    window = MainWindow(cfg, names, args.preview)
    controller = Controller(cfg, window, log, args.preview)
    app.aboutToQuit.connect(controller.shutdown)
    window.show()
    sys.exit(app.exec())
