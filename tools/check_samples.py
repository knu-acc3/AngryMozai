"""Точность модели на фразах, которые вы разметили (папка samples)."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from angrymozai.emotion import Emotion
from angrymozai.samples import SAMPLES, read
from angrymozai.tracker import MIN_SPEECH_S, RATE, TONES, WINDOW_S, WORDS


def answers(emotion, audio):
    """Ответы по ходу фразы, как в программе: последние секунды речи каждые 0,25 с."""
    ends = range(int(MIN_SPEECH_S * RATE), len(audio) + 1, RATE // 4)
    return np.array([emotion.predict(audio[max(0, end - int(WINDOW_S * RATE)):end]) for end in ends])


def main(folder=SAMPLES):
    files = [(path, k) for k, tone in enumerate(TONES) for path in sorted((folder / tone).glob("*.wav"))]
    if not files:
        raise SystemExit("Размеченных фраз пока нет")
    try:
        emotion = Emotion("gpu")
    except Exception as exc:  # noqa: BLE001
        print(f"Видеокарта недоступна ({str(exc)[:80]}), считаю на процессоре")
        emotion = Emotion("cpu")
    truth, whole, moments = [], [], []
    for path, tone in files:
        found = answers(emotion, read(path))
        truth.append(tone)
        whole.append(found.mean(axis=0).argmax())
        moments.append(np.mean(found.argmax(axis=1) == tone))
    truth, whole, moments = map(np.array, (truth, whole, moments))
    video = np.array([path.name.startswith("video-") for path, _ in files])
    print(f"Фраз {len(files)}. Верно по целой фразе {np.mean(whole == truth):.0%}, "
          f"в каждый момент речи {moments.mean():.0%}")
    for name, part in (("из игры", ~video), ("из видео", video)):
        if part.any() and not part.all():
            print(f"  {name}: {part.sum()} фраз, верно {np.mean(whole[part] == truth[part]):.0%}")
    present = np.unique(truth)
    print(f"В среднем по интонациям {np.mean([np.mean(whole[truth == c] == c) for c in present]):.0%} "
          f"(наугад {1 / len(TONES):.0%})\n")
    print(f"{'вы отметили':>12} " + " ".join(f"{WORDS[t]:>9}" for t in TONES) + "   <- ответ модели")
    for c in present:
        print(f"{WORDS[TONES[c]]:>12} " + " ".join(f"{np.sum(whole[truth == c] == j):9}" for j in range(len(TONES))))
    if len(files) < 100:
        print("\nФраз меньше 100: цифры пока приблизительные")


if __name__ == "__main__":
    main()
