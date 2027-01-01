"""Настройки программы. Окно меняет их на ходу и сохраняет в config.json."""
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
CONFIG = ROOT / "config.json"

CHOICES = {
    "source": ("others", "me", "all"),
    "style": ("graph", "text"),
    "device": ("gpu", "cpu"),
}
RANGES = {
    "update_s": (0.1, 3.0),
    "voices": (1, 2),
    "hold_s": (1.0, 15.0),
    "certainty": (0.2, 0.95),
    "osc_port": (1, 65535),
}


@dataclass
class Config:
    chatbox: bool = True        # Отправлять плашку в VRChat.
    source: str = "others"      # Чей голос слушать: собеседники, я, все.
    microphone: str = ""        # Название микрофона, пусто — системный по умолчанию.
    voices: int = 2             # Сколько голосов показывать одновременно.
    update_s: float = 0.5       # Пауза между обновлениями чатбокса.
    style: str = "graph"        # График или только слова.
    hold_s: float = 4.0         # Сколько секунд держать плашку после речи.
    certainty: float = 0.7      # Ниже этой уверенности вместо эмоции «спокойно».
    device: str = "gpu"
    osc_port: int = 9000

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.type is float and type(value) is int:
                value = float(value)
                setattr(self, f.name, value)
            if type(value) is not f.type:
                raise ValueError(f"{f.name}: нужен тип {f.type.__name__}")
            if f.name in CHOICES and value not in CHOICES[f.name]:
                raise ValueError(f"{f.name}: допустимо {', '.join(CHOICES[f.name])}")
            if f.name in RANGES:
                low, high = RANGES[f.name]
                if not math.isfinite(value) or not low <= value <= high:
                    raise ValueError(f"{f.name}: допустимо от {low} до {high}")

    def save(self, path=CONFIG):
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)


def load_config(path=CONFIG):
    if not path.exists():
        cfg = Config()
        cfg.save(path)
        return cfg
    # Испорченный файл не мешает запуску: верные значения берём, остальные заменяем обычными.
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError:
        data = {}
    good = {}
    for f in fields(Config):
        if isinstance(data, dict) and f.name in data:
            try:
                Config(**{f.name: data[f.name]})
                good[f.name] = data[f.name]
            except ValueError:
                pass
    return Config(**good)
