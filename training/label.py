"""Ответы обученных моделей на все обучающие записи: training/data/<набор>_soft.npy.

Нужны, чтобы следующая модель училась не только на грубых метках («happy» без деления на радость
и восторг), но и на согласованном мнении прежних. Подкасты вообще без меток, для них это
единственный источник. Запуск: python training/label.py tone_A.pt tone_B.pt ...
"""
import sys

import numpy as np
import torch

from export import balance
from model import VALIDATION, SpeechSet, ToneNet, logits, windows
from prepare import DATA
from vr_sound import RATE

LISTEN_S = 6
FRAMES = 240 * RATE         # Столько речи считаем за раз.


@torch.inference_mode()
def answers(net, data):
    """Вероятности для каждой записи целиком. Похожие по длине идут одной пачкой."""
    size = np.minimum(np.diff(data.ends), LISTEN_S * RATE) // 1600 * 1600
    order, out = np.argsort(size), np.zeros((len(size), len(net.out[-1].bias)), np.float16)
    at = int(np.searchsorted(size[order], RATE // 2))       # Обрывки короче полсекунды пропускаем.
    while at < len(order):
        width = int(size[order[at]])
        part = order[at:at + max(1, FRAMES // width)]
        part = part[size[part] < width + RATE // 2]
        sound = np.stack([data[k][:width] for k in part])
        with torch.autocast("cuda", dtype=torch.float16):
            out[part] = net(torch.from_numpy(sound).cuda()).float().softmax(1).cpu().numpy()
        at += len(part)
    return out


def main():
    names = sorted(p.name[:-10] for p in DATA.glob("*_train_index.npz"))
    total = dict.fromkeys(names, 0)
    for path in sys.argv[1:]:
        net = ToneNet().eval()
        net.load_state_dict(torch.load(DATA / path, map_location="cpu")["net"])
        net.cuda()
        shift = balance([(logits(net, x), y, weight) for x, y, weight in
                         ((*windows(name, limit, True, seed=5), weight) for name, limit, weight in VALIDATION)])
        for name in names:
            found = answers(net, SpeechSet(name)).astype(np.float32)
            if name.startswith("podcast"):      # Здесь важны доли интонаций, как в обычной речи.
                found = found * np.exp(shift)
                found /= np.maximum(found.sum(1, keepdims=True), 1e-9)
            total[name] = total[name] + found / len(sys.argv[1:])
        print("готово", path, flush=True)
    for name, soft in total.items():
        np.save(DATA / f"{name}_soft.npy", soft.astype(np.float16))
        sure = soft.max(1) > 0.5
        print(name, len(soft), "уверенно", f"{sure.mean():.0%}", np.bincount(soft.argmax(1)[sure], minlength=soft.shape[1]).tolist(), flush=True)


if __name__ == "__main__":
    main()
