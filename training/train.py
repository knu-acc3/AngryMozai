"""Дообучение GigaAM v4 на живой и актёрской речи с помехами игры.

Нужны отдельное окружение (training/requirements.txt), данные от prepare.py и около
4,5 ГБ видеопамяти. Лучший по проверочным голосам вес пишется в training/data/tone.pt.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, Dataset

from model import VALIDATION, SpeechSet, ToneNet, logits, recall, windows
from prepare import DATA
from scenes import TONES
from vr_sound import RATE, in_game

# Больше половины речи русская, подкасты и интервью — живой разговор. Остальные языки дают крик и редкие эмоции.
MIX = (("dusha_train", 0.17), ("dusha_more_train", 0.04), ("dialogs_train", 0.12), ("voices_train", 0.09), ("repv_train", 0.09),
       ("resd_train", 0.08), ("podcast_train", 0.10), ("talk_train", 0.07), ("meld_train", 0.05), ("cameo_train", 0.09),
       ("berst_train", 0.05), ("ears_train", 0.04), ("mead_train", 0.03), ("improv_train", 0.03), ("emov_train", 0.02),
       ("expresso_train", 0.02), ("jvnv_train", 0.01), ("emodb_train", 0.01))
MIX = [(name, share) for name, share in MIX if (DATA / f"{name}_index.npz").exists()
       and (name != "podcast_train" or (DATA / "podcast_train_soft.npy").exists())]
SHARES = np.array([share for _, share in MIX]) / sum(share for _, share in MIX)
SECONDS = 60             # Столько речи в пачке: короткие отрезки идут большими пачками.


class Batches(Dataset):
    """Готовые пачки одной длины. Половина голосов меняет темп и высоту."""

    def __init__(self, count, seed):
        self.count, self.seed, self.sets = count, seed, None

    def __len__(self):
        return self.count

    def _open(self):
        torch.set_num_threads(1)
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        self.sets, self.groups = [SpeechSet(name) for name, _ in MIX], []
        for data in self.sets:
            if data.yes.any():
                groups = data.groups(30)
                self.groups.append((groups, np.full(len(groups), 1 / len(groups))))
            else:                       # Без меток: доли как в жизни, эмоции берём только при высокой уверенности.
                best, sure = data.soft.argmax(1), data.soft.max(1)
                best = np.where(sure > np.where(best == 0, 0.5, 0.7), best, -1)[data.long]
                groups = [g for g in (data.long[best == c] for c in range(len(TONES))) if len(g) >= 100]
                share = np.array([len(g) for g in groups], float)
                self.groups.append((groups, share / share.sum()))

    def __getitem__(self, step):
        if self.sets is None:
            self._open()
        rng = np.random.default_rng((self.seed, step))
        length = rng.choice([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
        size, count = int(length * RATE), min(24, int(SECONDS / length))
        sound = np.zeros((count, size), np.float32)
        target, known = np.zeros((count, len(TONES)), np.float32), np.zeros((count, len(TONES)), bool)
        for j in range(count):
            audio = ()
            while len(audio) < 0.8 * size:
                which = rng.choice(len(MIX), p=SHARES)
                groups, share = self.groups[which]
                k = rng.choice(groups[rng.choice(len(groups), p=share)])
                audio = self.sets[which][k]
            if rng.random() < 0.5:
                step_size = rng.uniform(0.88, 1.13)
                audio = np.interp(np.arange(0, len(audio) - 1, step_size), np.arange(len(audio)), audio).astype(np.float32)
            audio = np.pad(audio, (max(0, size - len(audio)), 0))
            end = rng.integers(size, len(audio) + 1)
            audio = audio[max(0, end - size - 4000):end]
            if rng.random() < 0.8:
                crowd = self.sets[rng.integers(len(self.sets))]
                audio = in_game(audio, rng, lambda: crowd.anyone(rng))
            else:
                audio = audio * 10 ** (rng.uniform(-15, 5) / 20)
            data = self.sets[which]
            sound[j], (target[j], known[j]) = audio[-size:], data.target(k)
        return sound, target, known


def loss_of(output, target, known):
    """Интонации, которые набор не различает, в расчёт не идут."""
    logp = output.masked_fill(~known, -1e4).log_softmax(1)
    spread = -(logp * known).sum(1) / known.sum(1)
    return (-0.95 * (target * logp * known).sum(1) + 0.05 * spread).mean()


def hide(mel):
    """Прячет случайную полосу частот и кусок времени, чтобы модель не держалась за одну примету."""
    mel = mel.clone()
    for one in mel:
        if torch.rand(()) < 0.6:
            middle, wide = one.mean(), int(torch.randint(2, 13, ()))
            at = int(torch.randint(0, one.shape[0] - wide, ()))
            one[at:at + wide] = middle
            long = int(torch.randint(1, max(2, one.shape[1] // 7), ()))
            at = int(torch.randint(0, one.shape[1] - long, ()))
            one[:, at:at + long] = middle
    return mel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--rate", type=float, default=4e-5)
    parser.add_argument("--frozen", type=float, default=0.3, help="доля нижних слоёв без обучения")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--start", type=Path, help="продолжить с сохранённого tone.pt")
    parser.add_argument("--out", default="tone.pt", help="имя файла в training/data")
    args = parser.parse_args()
    torch.manual_seed(0)
    # Компьютером можно пользоваться во время обучения: низкий приоритет и запас видеопамяти для Windows.
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.cuda.set_per_process_memory_fraction(0.8)
    net = ToneNet().cuda().eval()
    if args.start:
        net.load_state_dict(torch.load(args.start, map_location="cpu")["net"])
    for p in net.encoder.parameters():
        p.requires_grad_(False)
    groups, count = [{"params": net.head(), "lr": 1e-3}], len(net.blocks)
    for i in range(int(count * args.frozen), count):
        part = [p for p in net.blocks[i].parameters() if p.is_floating_point()]
        for p in part:
            p.requires_grad_(True)
        groups.append({"params": part, "lr": args.rate * 0.9 ** (count - 1 - i)})
    params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], args.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    checks = [(name, weight, *windows(name, limit, True)) for name, limit, weight in VALIDATION if (DATA / f"{name}_index.npz").exists()]
    loader = DataLoader(Batches(args.steps, args.seed), batch_size=None, num_workers=4, prefetch_factor=4)
    best, average, losses, began = 0, None, [], time.time()
    for step, (sound, target, known) in enumerate(loader, 1):
        net.out.train()
        with torch.autocast("cuda", dtype=torch.float16):
            sound = sound.cuda(non_blocking=True)
            with torch.autocast("cuda", enabled=False):
                mel = net.mel(sound, torch.full((len(sound),), sound.shape[1], device="cuda"))[0]
            output = net.from_mel(hide(mel))
        loss = loss_of(output.float(), target.cuda(), known.cuda())
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        losses.append(loss.item())
        # Во второй половине копим среднее весов в обычной памяти: видеопамяти на копию не хватает.
        if step >= args.steps // 2 and step % 20 == 0:
            now = [p.detach().cpu() for p in params]
            if average is None:
                average = now
            else:
                for a, p in zip(average, now):
                    a.lerp_(p, 0.18)
        if step % max(200, args.steps // 8) and step != args.steps:
            continue
        current = [p.detach().cpu().clone() for p in params]
        for p, a in zip(params, average or current):
            p.data.copy_(a)
        net.out.eval()
        marks = [recall(logits(net, x).argmax(1), y) for _, _, x, y in checks]
        mark = float(np.average(marks, weights=[c[1] for c in checks]))
        print(f"{step} ошибка {np.mean(losses[-200:]):.3f} проверка {mark:.3f}",
              " ".join(f"{c[0].split('_')[0]} {m:.0%}" for c, m in zip(checks, marks)), f"{time.time() - began:.0f} с", flush=True)
        if mark > best:
            best = mark
            torch.save({"net": net.state_dict(), "step": step, "score": best}, DATA / args.out)
        for p, c in zip(params, current):
            p.data.copy_(c)
        torch.cuda.empty_cache()
    print("Лучшая проверка", round(best, 3))


if __name__ == "__main__":
    main()
