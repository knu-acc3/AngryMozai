"""Режет запись стрима или видео на фразы для окна разметки.

Запись проходит тот же путь, что и звук игры: разделение людей, затем интонация. Час разбирается
за несколько минут. Нужен ffmpeg. В samples попадает не всё подряд, а понемногу каждой интонации.
"""
import argparse
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from angrymozai.config import Config
from angrymozai.engine import Engine
from angrymozai.samples import SAMPLES, Collector, waiting
from angrymozai.tracker import RATE

FRAME = 512


def sound(path, minutes):
    """Звук файла кусками по 32 мс, моно 16 кГц."""
    limit = ["-t", str(minutes * 60)] if minutes else []
    with subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), *limit, "-vn", "-ac", "1",
                           "-ar", str(RATE), "-f", "f32le", "-"], stdout=subprocess.PIPE) as process:
        while len(data := process.stdout.read(FRAME * 4)) == FRAME * 4:
            yield np.frombuffer(data, np.float32)
    if process.returncode:
        raise SystemExit("ffmpeg не смог прочитать файл")


def split(engine, blocks, folder):
    collector = Collector(lambda _: None, folder, tag="video-", limit=None)
    collector.on = True
    engine.room.listener = collector.hear
    now = 0.0
    for i, block in enumerate(blocks, 1):
        now = i * FRAME / RATE
        engine.process("others", block, now)
        collector.finish(now, engine.room.voices)
        if i % (600 * RATE // FRAME) == 0:
            print(f"{now / 60:.0f} мин, фраз {collector.saved}", flush=True)
    collector.finish(now + 10, engine.room.voices)
    return now


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    parser.add_argument("--count", type=int, default=200, help="сколько фраз оставить")
    parser.add_argument("--minutes", type=float, help="разобрать только начало")
    args = parser.parse_args()
    if not args.file.is_file():
        raise SystemExit("Файл не найден")
    if not shutil.which("ffmpeg"):
        raise SystemExit("Нужен ffmpeg: winget install Gyan.FFmpeg.Essentials")
    engine = Engine(Config(), lambda _: None, print, sources=False)
    engine.start_models()
    with tempfile.TemporaryDirectory() as folder:
        length = split(engine, sound(args.file, args.minutes), Path(folder))
        found = waiting(Path(folder), random.Random(0).random)
        for path in found[:args.count]:
            target = SAMPLES / "new" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, target)
    print(f"Разобрано {length / 60:.0f} мин, найдено фраз {len(found)}, оставлено {min(len(found), args.count)}. "
          "Откройте программу и нажмите «Разметить».")


if __name__ == "__main__":
    main()
