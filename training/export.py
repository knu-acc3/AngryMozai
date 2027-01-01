"""Перевод обученной модели в models/emotion/model.onnx (половинная точность) и итоговые цифры."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnxconverter_common import float16
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from model import VALIDATION, ToneNet, logits, recall, windows
from prepare import DATA
from scenes import TONES

CALM = 2.0              # Спокойная речь в разговоре звучит чаще всего, поэтому её ошибки весят вдвое больше.
LAUGH = 0.8             # На живой речи (NonverbalTTS) смех находится в 56% фраз вместо 39%, ложных 3% вместо 1%.
REPORT = ("voices", "dusha_check", "repv", "resd", "dialogs", "talk", "berst", "emilia")
OUT = Path(__file__).resolve().parents[1] / "models" / "emotion"


class FromMel(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, mel):
        return self.net.from_mel(mel)


def balance(parts):
    """Поправка к каждой интонации: чтобы редкие не всплывали в спокойной речи, а частые не глушили редкие."""
    def score(shift):
        total = 0
        for output, truth, weight in parts:
            right = truth >> (output + shift).argmax(1) & 1
            marks = np.unique(truth)
            total += weight * np.average([right[truth == m].mean() for m in marks], weights=[CALM if m == 1 else 1 for m in marks])
        return total / sum(weight for *_, weight in parts) - 0.004 * np.abs(shift).mean()

    shift, steps = np.zeros(len(TONES)), np.arange(-1.5, 1.6, 0.15)
    for _ in range(4):
        for one in np.eye(len(TONES)):
            shift = shift + one * steps[int(np.argmax([score(shift + one * d) for d in steps]))]
    return shift - shift.mean()


def temperature(parts):
    """Подгоняет уверенность под реальную долю верных ответов."""
    def loss(t):
        total = []
        for output, truth, _ in parts:
            p = np.exp(output / t - (output / t).max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            allowed = truth[:, None] >> np.arange(len(TONES)) & 1
            total.append(-np.log(np.maximum((p * allowed).sum(axis=1), 1e-9)).mean())
        return np.mean(total)
    return float(min(np.arange(0.5, 3, 0.05), key=loss))


def to_half(model):
    """float16 внутри, float32 на входе и выходе. Явные Cast к float32 из графа тоже переводим."""
    casts = {n.name for n in model.graph.node if n.op_type == "Cast"}
    model = float16.convert_float_to_float16(model, keep_io_types=True)
    for node in model.graph.node:
        if node.op_type == "Cast" and node.name in casts:
            for item in node.attribute:
                if item.name == "to" and item.i == onnx.TensorProto.FLOAT:
                    item.i = onnx.TensorProto.FLOAT16
    del model.graph.value_info[:]
    return model


def main():
    saved = torch.load(DATA / "tone.pt", map_location="cpu")
    net = ToneNet().eval()
    net.load_state_dict(saved["net"])
    print("Шаг", saved["step"], "проверка", round(saved["score"], 3))
    net.cuda()
    parts = [(logits(net, x), y, weight) for x, y, weight in
             ((*windows(name, limit, True, seed=5), weight) for name, limit, weight in VALIDATION)]
    shift = balance(parts)
    shift[TONES.index("amused")] += LAUGH
    print("Поправки", dict(zip(TONES, shift.round(2).tolist())))
    with torch.no_grad():
        net.out[-1].bias += torch.tensor(shift, dtype=torch.float32, device="cuda")
    warmth = temperature([(output + shift, truth, weight) for output, truth, weight in parts])
    report = {}
    for name in REPORT:
        for noisy in (False, True):
            x, y = windows(f"{name}_test", 500, noisy)
            report[f"{name}{' помехи' if noisy else ''}"] = mark = round(recall(logits(net, x).argmax(1), y), 3)
            print(f"{name:12} {'помехи' if noisy else 'чисто':7} {mark:.0%}")
    net.cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    full, half_size = OUT / "full.onnx", OUT / "model.onnx"
    mel = net.mel(torch.randn(1, 40000) * 0.05, torch.tensor([40000]))[0]
    with net.encoder.onnx_export_mode(), torch.inference_mode():
        torch.onnx.export(FromMel(net).eval(), (mel,), str(full), input_names=["mel"], output_names=["logits"],
                          dynamic_axes={"mel": {0: "batch", 2: "frames"}, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
    onnx.save(to_half(onnx.load(str(full))), str(half_size))
    # Запасная копия для процессора: программа берёт её, пока видеокарта недоступна.
    spare = OUT / "model_cpu.onnx"
    quantize_dynamic(str(full), str(spare), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    session = ort.InferenceSession(str(half_size), providers=["CPUExecutionProvider"])
    for seconds in (0.7, 1.3, 3):
        mel = net.mel(torch.randn(1, int(seconds * 16000)) * 0.05, torch.tensor([int(seconds * 16000)]))[0]
        with torch.inference_mode():
            gap = np.abs(session.run(None, {"mel": mel.numpy()})[0] - net.from_mel(mel).numpy()).max()
        if gap > 0.1:
            raise RuntimeError(f"ONNX расходится с PyTorch на {gap:.3f}")
    light, same = ort.InferenceSession(str(spare), providers=["CPUExecutionProvider"]), []
    for wave in windows("voices_test", 400, True)[0][::3]:
        mel = net.mel(torch.from_numpy(wave)[None], torch.tensor([len(wave)]))[0].numpy()
        same.append(light.run(None, {"mel": mel})[0].argmax() == session.run(None, {"mel": mel})[0].argmax())
    print(f"Сжатая копия для процессора отвечает так же в {np.mean(same):.0%} случаев")
    full.unlink()
    (OUT / "meta.json").write_text(json.dumps({"base": "GigaAM v4_ssl", "labels": TONES, "temperature": round(warmth, 2),
                                               "recall": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Готово:", half_size)


if __name__ == "__main__":
    main()
