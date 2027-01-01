"""Имитация голоса в VRChat: микрофон, Opus, расстояние, эхо мира, чужие голоса, музыка."""
import io

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
import soundfile as sf

RATE = 16000


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def load(source):
    """Файл или байты записи -> моно 16 кГц."""
    data, rate = sf.read(io.BytesIO(source) if isinstance(source, bytes) else str(source),
                         dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if rate != RATE:
        common = np.gcd(rate, RATE)
        data = resample_poly(data, RATE // common, rate // common).astype(np.float32)
    return data


def trim(audio, pad=1600):
    """Убирает тишину по краям: порог −35 дБ от самого громкого кадра."""
    count = len(audio) // 320
    if count < 5:
        return audio
    energy = np.sqrt((audio[:count * 320].reshape(count, 320) ** 2).mean(axis=1))
    loud = np.flatnonzero(energy >= max(energy.max() * 0.018, 1e-9))
    if not len(loud):
        return audio[:0]
    return audio[max(0, loud[0] * 320 - pad):(loud[-1] + 1) * 320 + pad]


def opus(audio, level):
    """Сжатие и обратная распаковка тем же кодеком, что у голоса в игре."""
    buffer = io.BytesIO()
    peak = max(1.0, np.abs(audio).max() * 1.05)
    sf.write(buffer, audio / peak, RATE, format="OGG", subtype="OPUS", compression_level=level)
    buffer.seek(0)
    out = sf.read(buffer, dtype="float32")[0]
    return np.pad(out, (0, max(0, len(audio) - len(out))))[:len(audio)] * peak


def room_train(rng):
    size = int(rng.uniform(0.08, 0.6) * RATE)
    echo = rng.standard_normal(size) * np.exp(-6.9 * np.arange(size) / size)
    echo *= 10 ** (-rng.uniform(0, 14) / 20) / np.sqrt((echo ** 2).sum())
    echo[0] = 1
    return echo


def room_test(rng):
    """Другое устройство эха, чтобы проверка не повторяла обучение."""
    size = int(rng.uniform(0.2, 0.5) * RATE)
    echo = np.zeros(size)
    echo[0] = 1
    for delay in rng.uniform(0.003, 0.05, 8):
        echo[int(delay * RATE)] += rng.choice([-1, 1]) * rng.uniform(0.15, 0.5) * np.exp(-delay * 20)
    late = int(0.03 * RATE)
    tail = size - late
    echo[late:] += rng.laplace(size=tail) * np.exp(-5 * np.arange(tail) / tail) * rng.uniform(0.01, 0.03)
    return echo


def noise(rng, size, slope):
    spectrum = np.fft.rfft(rng.standard_normal(size))
    return np.fft.irfft(spectrum / (np.arange(len(spectrum)) + 20) ** slope, size)


def music(rng, size):
    time = np.arange(size) / RATE
    out = np.zeros(size)
    beat, root = rng.uniform(0.35, 0.7), rng.uniform(90, 220)
    for k in range(int(size / RATE / beat) + 1):
        start = int(k * beat * RATE)
        part = time[:size - start]
        if not len(part):
            break
        for ratio in rng.choice([1, 1.26, 1.5, 2, 2.52, 3], 3, replace=False):
            tone = root * ratio * rng.choice([1, 1.122, 0.89])
            out[start:] += np.sin(2 * np.pi * tone * part) * np.exp(-part * 3)
        hit = min(len(part), 1600)
        out[start:start + hit] += rng.standard_normal(hit) * np.exp(-np.arange(hit) / 200) * 0.8
    return out


def at_level(voice, extra, snr):
    return extra * rms(voice) / max(rms(extra), 1e-6) * 10 ** (-snr / 20)


def in_game(audio, rng, others, test=False):
    """others() отдаёт случайную чужую речь для фона."""
    audio = np.asarray(audio, np.float64)
    size, hard = len(audio), rng.uniform(0, 1)
    if not test and rng.random() < 0.12:
        # Почти без слов: остаются высота и ритм голоса, модель учится слушать интонацию.
        audio = sosfilt(butter(4, rng.uniform(500, 1200), "low", fs=RATE, output="sos"), audio)
    if rng.random() < 0.5:
        audio = sosfilt(butter(2, rng.uniform(80, 280), "high", fs=RATE, output="sos"), audio)
    if rng.random() < 0.3 + 0.5 * hard:
        audio = sosfilt(butter(rng.integers(2, 5), rng.uniform(3200, 7600), "low", fs=RATE, output="sos"), audio)
    if rng.random() < 0.2:
        audio = np.tanh(audio / max(rms(audio), 1e-5) * rng.uniform(0.15, 0.5))
    if rng.random() < 0.6:
        audio = opus(np.asarray(audio, np.float32), float(rng.uniform(0.75, 1)))
    if rng.random() < 0.35 + 0.6 * hard:
        audio = fftconvolve(audio, (room_test if test else room_train)(rng))[:size]
    voice = audio
    if rng.random() < 0.25 + 0.6 * hard:
        crowd = np.zeros(size)
        for _ in range(rng.integers(1, 4)):
            other = others()
            other = np.roll(np.resize(other, max(size, len(other))), rng.integers(len(other)))[:size]
            crowd += other / max(rms(other), 1e-5)
        if rng.random() < 0.6:
            crowd = fftconvolve(crowd, room_train(rng))[:size]
        audio = audio + at_level(voice, crowd, rng.uniform(20 - 16 * hard, 28 - 14 * hard))
    if rng.random() < 0.5:
        audio = audio + at_level(voice, noise(rng, size, rng.uniform(0, 1.1)), rng.uniform(28 - 16 * hard, 40 - 16 * hard))
    if rng.random() < 0.15 + 0.35 * hard:
        audio = audio + at_level(voice, music(rng, size), rng.uniform(22 - 14 * hard, 30 - 14 * hard))
    return np.asarray(audio / max(rms(audio), 1e-5) * 10 ** (rng.uniform(-38, -14) / 20), np.float32)
