"""Энкодер GigaAM v4 с головой на десять интонаций, наборы данных и общая оценка."""
import numpy as np
import torch
from torch import nn

from prepare import DATA
from scenes import TONES
from vr_sound import RATE, in_game

# По этим голосам выбирается лучший вес, на них не учим. Последнее число — вес в общей оценке.
VALIDATION = (("voices_val", 300, 2), ("dusha_check_val", 400, 2), ("repv_val", 200, 1.5), ("resd_val", 200, 1.5),
              ("dialogs_val", 320, 2), ("talk_val", 240, 2), ("berst_val", 210, 1), ("mead_val", 210, 0.5), ("cameo_val", 210, 0.5))


class SpeechSet:
    def __init__(self, name):
        index = np.load(DATA / f"{name}_index.npz")
        self.name, self.store = name, np.memmap(DATA / f"{name}.i16", np.int16, "r")
        self.ends, self.yes, self.voice = index["ends"], index["yes"].astype(np.int64), index["voice"]
        # Интонации, которые набор вообще различает. Про остальные его метки ничего не говорят,
        # кроме спокойной речи: она исключает все эмоции.
        whole = int(np.bitwise_or.reduce(self.yes))
        self.known = np.where(self.yes == 1, (1 << len(TONES)) - 1, whole)
        self.long = np.flatnonzero(np.diff(self.ends) > 0.8 * RATE)
        soft = DATA / f"{name}_soft.npy"        # Мнение прежних моделей, если его посчитал label.py.
        self.soft = np.load(soft, mmap_mode="r") if soft.exists() else None

    def __getitem__(self, k):
        return self.store[self.ends[k]:self.ends[k + 1]].astype(np.float32) / 32768

    def groups(self, least):
        """Записи по меткам. Метки, где записей единицы, пропускаем: они бы повторялись без конца."""
        found = [self.long[self.yes[self.long] == m] for m in np.unique(self.yes[self.long]) if m]
        return [g for g in found if len(g) >= least]

    def target(self, k):
        """Чему учить на записи k: метка, а внутри и вокруг неё мнение прежних моделей."""
        power = 1 << np.arange(len(TONES))
        yes, known = (self.yes[k] & power) > 0, (self.known[k] & power) > 0
        if self.soft is None:
            return yes / yes.sum(), known
        soft = np.asarray(self.soft[k], np.float32) + 1e-4
        if not yes.any():                       # Подкасты без меток.
            return soft / soft.sum(), np.ones(len(TONES), bool)
        inside, around = soft * yes, soft * known
        return 0.75 * inside / inside.sum() + 0.25 * around / around.sum(), known

    def anyone(self, rng):
        return self[self.long[rng.integers(len(self.long))]]


class ToneNet(nn.Module):
    """Средние и разброс признаков с пяти уровней энкодера -> логиты."""

    def __init__(self, checkpoint=DATA / "raw" / "v4_ssl.ckpt"):
        super().__init__()
        from gigaam.model import GigaAM
        from omegaconf import OmegaConf
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        base = GigaAM(OmegaConf.create(saved["cfg"]))
        base.load_state_dict(saved["state_dict"])
        self.mel, self.encoder = base.preprocessor, base.encoder
        stacks = self.encoder.encoder.encoders
        self.blocks = [layer for stack in stacks for layer in stack.layers]
        count = len(self.blocks)
        ends = {int(e) for e in np.cumsum([len(s.layers) for s in stacks]) - 1}
        self.levels = sorted(ends | {count // 3, count // 2, 3 * count // 4})
        sizes = [self.encoder.layer_dims[i] for i in self.levels]
        self.norm = nn.ModuleList(nn.LayerNorm(2 * d) for d in sizes)
        self.proj = nn.ModuleList(nn.Linear(2 * d, 256) for d in sizes)
        self.weight = nn.Parameter(torch.zeros(len(sizes)))
        self.out = nn.Sequential(nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(256, len(TONES)))
        self.seen = {}
        for i in self.levels:
            self.blocks[i].register_forward_hook(lambda _m, _x, y, i=i: self.seen.__setitem__(i, y))

    def head(self):
        return [p for part in (self.norm, self.proj, self.out) for p in part.parameters()] + [self.weight]

    def from_mel(self, mel):
        self.seen.clear()
        size = torch.full((mel.shape[0],), mel.shape[2], device=mel.device, dtype=torch.int64)
        self.encoder(mel, size)
        share, total = self.weight.softmax(0), 0
        for k, i in enumerate(self.levels):
            x = self.seen[i].float()
            pooled = torch.cat((x.mean(1), x.var(1, unbiased=False).add(1e-6).sqrt()), 1)
            total = total + share[k] * self.proj[k](self.norm[k](pooled))
        return self.out(total)

    def forward(self, wave):
        with torch.autocast("cuda", enabled=False):
            size = torch.full((len(wave),), wave.shape[1], device=wave.device)
            mel = self.mel(wave.float(), size)[0]
        return self.from_mel(mel)


def windows(name, limit, noisy, seed=7):
    """Последние 1, 2 и 4 секунды речи в случайный момент: так модель работает в программе."""
    rng = np.random.default_rng(seed)
    data = SpeechSet(name)
    groups = [rng.permutation(g) for g in data.groups(10)]
    index = np.concatenate([g[:limit // len(groups)] for g in groups])
    sound, truth = [], []
    for k in index:
        audio = data[k]
        if noisy:
            audio = in_game(audio, rng, lambda: data.anyone(rng), test=True)
        for seconds in (1, 2, 4):
            size = seconds * RATE
            if len(audio) >= size:
                end = rng.integers(size, len(audio) + 1)
                sound.append(audio[end - size:end])
                truth.append(data.yes[k])
    return sound, np.array(truth)


@torch.inference_mode()
def logits(net, sound, batch=48):
    out = [None] * len(sound)
    sizes = np.array([len(x) for x in sound])
    for size in np.unique(sizes):
        group = np.flatnonzero(sizes == size)
        for i in range(0, len(group), batch):
            part = group[i:i + batch]
            with torch.autocast("cuda", dtype=torch.float16):
                y = net(torch.from_numpy(np.stack([sound[k] for k in part])).cuda())
            for k, row in zip(part, y.float().cpu().numpy()):
                out[k] = row
    return np.stack(out)


def recall(guess, truth):
    """Средняя полнота по меткам набора. Ответ верен, если он среди интонаций, которые метка допускает."""
    right = truth >> guess & 1
    return float(np.mean([right[truth == m].mean() for m in np.unique(truth)]))
