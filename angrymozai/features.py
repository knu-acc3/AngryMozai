"""Лог-мел спектрограммы на numpy, без torch. Совпадают с обучающими фронтендами моделей."""
import numpy as np

RATE = 16000


def _slaney_hz(mel):
    # Линейная шкала до 1 кГц и логарифмическая выше.
    linear = mel * 200.0 / 3
    return np.where(mel < 15, linear, 1000 * np.exp((mel - 15) * np.log(6.4) / 27))


def _slaney_mel(hz):
    return hz * 3 / 200 if hz < 1000 else 15 + np.log(hz / 1000) * 27 / np.log(6.4)


def slaney_filters(bands, n_fft, rate=RATE):
    edges = _slaney_hz(np.linspace(0, _slaney_mel(rate / 2), bands + 2))
    return _triangles(edges, n_fft, rate) * (2 / (edges[2:] - edges[:-2]))[:, None]


def htk_filters(bands, n_fft, rate=RATE):
    top = 2595 * np.log10(1 + rate / 2 / 700)
    return _triangles(700 * (10 ** (np.linspace(0, top, bands + 2) / 2595) - 1), n_fft, rate)


def _triangles(edges, n_fft, rate):
    bins = np.linspace(0, rate / 2, n_fft // 2 + 1)
    up = (bins - edges[:-2, None]) / np.diff(edges)[:-1, None]
    down = (edges[2:, None] - bins) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(up, down))


def power_mel(signal, window, n_fft, hop, filters):
    """signal должен начинаться с первого отсчёта первого кадра. Возвращает [кадры, полосы]."""
    frames = np.lib.stride_tricks.sliding_window_view(signal, n_fft)[::hop]
    spec = np.fft.rfft(frames * window, axis=1)
    return (spec.real ** 2 + spec.imag ** 2) @ filters.T


class DiarizerMel:
    """Поток кадров по 10 мс для Nemotron: предыскажение, окно Ханна 25 мс, 128 полос."""

    N_FFT, HOP, BANDS = 512, 160, 128

    def __init__(self):
        self.filters = slaney_filters(self.BANDS, self.N_FFT).astype(np.float32)
        window = np.hanning(400)
        self.window = np.pad(window, 56).astype(np.float32)
        self.reset()

    def reset(self):
        # Полкадра нулей впереди повторяют центрированное окно на всей записи.
        self.signal = np.zeros(self.N_FFT // 2, dtype=np.float32)
        self.previous = 0.0

    def feed(self, chunk):
        if len(chunk):
            shifted = np.concatenate(([self.previous], chunk[:-1]))
            self.previous = float(chunk[-1])
            self.signal = np.concatenate((self.signal, chunk - 0.97 * shifted)).astype(np.float32)
        count = (len(self.signal) - self.N_FFT) // self.HOP + 1
        if count <= 0:
            return np.empty((0, self.BANDS), dtype=np.float32)
        used = self.signal[:(count - 1) * self.HOP + self.N_FFT]
        mel = np.log(power_mel(used, self.window, self.N_FFT, self.HOP, self.filters) + 2 ** -24)
        self.signal = self.signal[count * self.HOP:]
        return mel.astype(np.float32)
