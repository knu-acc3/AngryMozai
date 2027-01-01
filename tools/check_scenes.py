"""Проверка всей цепочки на сценках: голоса, эхо, шум и музыка, как в игре.

Берёт только проверочные голоса из references, которых модель не слышала при обучении.
Считает, что увидел бы собеседник на плашке в каждый момент своей речи.
"""
import argparse
from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from angrymozai.config import Config
from angrymozai.engine import Engine
from angrymozai.tracker import RATE, TONES
from scenes import build

FRAME = 512


def play(engine, mix):
    """Подаёт запись кусками по 32 мс с часами самой записи. Возвращает показанное."""
    engine.game.reset()
    engine.room.voices = {}
    shown = []
    for i in range(0, len(mix) - FRAME + 1, FRAME):
        now = (i + FRAME) / RATE
        engine.process("others", mix[i:i + FRAME], now)
        shown.append((now, {v.number: v.tone for v in engine.room.shown(now)}))
    return shown


def score(shown, active, tone):
    """Сопоставляет номера плашек людям и сравнивает слова с разметкой."""
    people = active.shape[1]
    seen = np.zeros((9, people))
    rows = []
    for now, cards in shown:
        frame = min(int(now * 100) - 35, len(active) - 1)      # Минус задержка разделения голосов.
        if frame < 0 or active[frame].sum() != 1:
            continue
        person = int(active[frame].argmax())
        for number in cards:
            seen[number, person] += 1
        rows.append((now, frame, person, cards))
    best = max(permutations(range(9), people), key=lambda p: sum(seen[p[k], k] for k in range(people)))
    right = close = named = total = 0
    waits, start = [], None
    before = None
    for now, frame, person, cards in rows:
        truth = tone[frame, person]
        if before != (person, truth):
            before, start = (person, truth), now
            waiting = True
        word = cards.get(best[person])
        if waiting and word == TONES[truth]:
            waits.append(now - start)
            waiting = False
        if now - start < 1.0:
            continue                    # Первую секунду человека ещё слушаем.
        total += 1
        named += word is not None
        right += word == TONES[truth]
        joy = ("positive", "enthusiasm")
        close += word == TONES[truth] or (word in joy and TONES[truth] in joy)
    return right / total, close / total, named / total, waits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=4, help="сценок каждого вида")
    args = parser.parse_args()
    engine = Engine(Config(), lambda _: None, print, sources=False)
    engine.load("gpu")
    everything = []
    for people, mode in ((1, "clean"), (1, "game"), (2, "clean"), (2, "game")):
        results, waits = [], []
        for seed in range(args.scenes):
            mix, active, tone, _ = build(100 * people + seed, people, 45, mode)
            *result, wait = score(play(engine, mix), active, tone)
            results.append(result)
            waits += wait
        mean = np.mean(results, axis=0)
        everything.append(mean)
        print(f"Голосов {people}, {'помехи' if mode == 'game' else 'чисто '}: слово верно {mean[0]:.0%}, "
              f"с точностью до радость/восторг {mean[1]:.0%}, слово показано {mean[2]:.0%}, "
              f"верное слово через {np.median(waits):.1f} с", flush=True)
    print(f"В среднем верно {np.mean(everything, axis=0)[0]:.0%}")
    sound = build(1, 2, 20, "game")[0]
    engine.game.reset()
    engine.cost.clear()
    began = time.perf_counter()
    busy = []
    for i in range(0, len(sound) - FRAME, FRAME):
        t0 = time.perf_counter()
        engine.process("others", sound[i:i + FRAME], i / RATE)
        busy.append(time.perf_counter() - t0)
    print(f"Расчёт занимает {sum(busy) / (len(sound) / RATE):.0%} времени, самый долгий шаг {1000 * max(busy):.0f} мс, "
          f"20 с звука за {time.perf_counter() - began:.1f} с")


if __name__ == "__main__":
    main()
