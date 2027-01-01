"""Интонация по голосу: дообученный GigaAM v4 в ONNX и общий запуск моделей."""
import json
import os
from pathlib import Path
import sysconfig

import numpy as np

from .config import MODELS
from .features import RATE, htk_filters, power_mel
from .tracker import TONES


def _find_cuda():
    """cuDNN догружает свои части через PATH, поэтому папки библиотек добавляем туда сами."""
    import onnxruntime as ort

    folder = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    bins = [str(p) for p in folder.glob("*/bin") if str(p) not in os.environ["PATH"]]
    os.environ["PATH"] = os.pathsep.join(bins + [os.environ["PATH"]])
    ort.preload_dlls(directory="")


def open_session(path, device, threads=2, probe=None):
    """Сессия ONNX Runtime. probe — входы для пробного запуска на видеокарте.

    Ошибку видеокарты не прячем: ORT по умолчанию молча переходит на процессор, и расчёт
    начинает отставать. Что делать дальше, решает Engine.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = threads
    if device != "gpu":
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    _find_cuda()
    gpu = ("CUDAExecutionProvider", {
        # Память берём по факту: игре она нужнее.
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_use_max_workspace": "0",
        "cudnn_conv_algo_search": "HEURISTIC",
    })
    session = ort.InferenceSession(str(path), options, providers=[gpu, "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA не запустилась")
    session.disable_fallback()
    if probe is not None:
        session.run(None, probe)
    return session


class Emotion:
    """Вероятности интонаций для куска речи одного человека, порядок как в TONES."""

    N_FFT, HOP, BANDS = 320, 160, 64

    def __init__(self, device, folder=MODELS / "emotion"):
        self.device = device
        probe = {"mel": np.full((1, self.BANDS, 199), -8, np.float32)}
        # Для процессора своя сжатая копия: половинная точность на нём в разы медленнее.
        name = "model.onnx" if device == "gpu" else "model_cpu.onnx"
        self.session = open_session(folder / name, device, threads=4 if device == "cpu" else 2, probe=probe)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.temperature = meta["temperature"]
        self.places = [TONES.index(name) for name in meta["labels"]]
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.N_FFT) / self.N_FFT)).astype(np.float32)
        self.filters = htk_filters(self.BANDS, self.N_FFT).astype(np.float32)

    def mel(self, audio):
        power = power_mel(audio, self.window, self.N_FFT, self.HOP, self.filters)
        return np.log(np.clip(power, 1e-9, 1e9)).astype(np.float32).T

    def predict(self, audio):
        logits = self.session.run(["logits"], {"mel": self.mel(np.asarray(audio, np.float32))[None]})[0][0]
        logits = logits.astype(np.float64) / self.temperature
        exp = np.exp(logits - logits.max())
        probs = np.zeros(len(TONES))
        probs[self.places] = exp / exp.sum()
        return probs

    def warmup(self):
        for seconds in (1, 2):
            self.predict(np.random.default_rng(0).standard_normal(seconds * RATE).astype(np.float32) * 0.01)
