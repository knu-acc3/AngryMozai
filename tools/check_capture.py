"""Проверка изоляции процессов тихим тоном 400 Гц. VRChat и OSC не нужны."""
import io
import subprocess
import sys
import threading
import time
import wave
import winsound
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from angrymozai.audio import game_audio


def play():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, 48000, 0, "NONE", ""))
        signal = np.hanning(24000) * np.sin(2 * np.pi * 400 * np.arange(24000) / 48000)
        w.writeframes((30 * signal).astype("<i2").tobytes())
    time.sleep(.25)
    winsound.PlaySound(buf.getvalue(), winsound.SND_MEMORY | winsound.SND_NODEFAULT)


def read(proc):
    stream = game_audio(proc, threading.Event())
    try:
        next(stream)
        start = time.monotonic()
        thread = threading.Thread(target=play)
        thread.start()
        blocks = []
        while time.monotonic() - start < 1.15:
            blocks.append(next(stream))
        thread.join()
        return np.concatenate(blocks)
    finally:
        stream.close()


if __name__ == "__main__":
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"]) as child:
        silent = read(psutil.Process(child.pid))
        own = read(psutil.Process())
    freq = np.argmax(abs(np.fft.rfft(own))) * 16000 / len(own)
    print(f"Нужный процесс: {freq:.1f} Гц, пик {abs(own).max():.7f}. Соседний процесс: пик {abs(silent).max():.7f}")
    if abs(freq - 400) > 2 or abs(silent).max() >= .01 * abs(own).max():
        raise SystemExit("Изоляция не подтверждена или звук на компьютере выключен")
