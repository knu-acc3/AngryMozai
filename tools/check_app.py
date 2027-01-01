"""Сквозная проверка: сценка в реальном времени -> анализ -> окно -> OSC-пакеты на временный порт.

Игра не нужна, настоящий порт VRChat не используется. Показывает нагрузку на видеокарту.
"""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from PySide6.QtWidgets import QApplication
from pythonosc.osc_message import OscMessage

from angrymozai.app import Controller
from angrymozai.config import Config
from angrymozai.ui import MainWindow
from scenes import build

SECONDS = 30


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        return [float(x) for x in out.split(",")]
    except (OSError, subprocess.CalledProcessError, ValueError):
        return [0.0, 0.0, 0.0]


def main():
    port = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    port.bind(("127.0.0.1", 0))
    port.setblocking(False)
    cfg = Config(update_s=0.2, osc_port=port.getsockname()[1])
    app = QApplication([])
    idle = gpu()
    window = MainWindow(cfg)
    control = Controller(cfg, window, print, preview=True, sources=False)       # Настройки не сохраняем.
    began = time.monotonic()
    while control.device is None:
        app.processEvents()
        time.sleep(0.01)
        if time.monotonic() - began > 60 or not control.engine.thread.is_alive():
            raise SystemExit("Модели не загрузились")
    print(f"Готово к работе через {time.monotonic() - began:.1f} с, расчёт на {control.device}")
    sound, _, _, who = build(203, 2, SECONDS, "game")
    window.show()
    texts, load, sent, start, measured = [], [], 0, time.monotonic(), 0
    while (now := time.monotonic() - start) < SECONDS:
        while sent < len(sound) and sent / 16000 <= now:
            control.engine.deliver("others", sound[sent:sent + 512])
            sent += 512
        app.processEvents()
        try:
            while True:
                texts.append((now, OscMessage(port.recv(4096)).params[0]))
        except BlockingIOError:
            pass
        if now - measured > 1:
            measured = now
            load.append(gpu())
        time.sleep(0.004)
    control.shutdown()
    final = OscMessage(port.recv(4096)).params[0]
    memory, use, power = np.mean(load[3:], axis=0)
    gaps = np.diff([t for t, _ in texts])
    print(f"Голоса сценки: {', '.join(who)}. Плашек отправлено {len(texts)}, обычная пауза {np.median(gaps):.2f} с")
    print("Последняя плашка:", texts[-1][1].replace("\n", " / "))
    print(f"Видеопамять +{memory - idle[0]:.0f} МБ, загрузка видеокарты {use:.0f}%, {power:.0f} Вт")
    print(f"Один шаг анализа: {np.mean(control.engine.cost):.0f} мс в среднем")
    if final != "" or not texts or control.engine.thread.is_alive():
        raise SystemExit("Плашка не очищена при выходе или анализ не остановился")
    print("Сквозная проверка пройдена")


if __name__ == "__main__":
    main()
