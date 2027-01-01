"""Смена мира по журналу VRChat: в новом мире другие люди, прежние голоса пора забыть.

Из журнала берётся только сам факт перехода. Имена и адреса миров не читаются и не сохраняются.
Если журнал в игре выключен, всё работает как без него.
"""
from pathlib import Path
import time

FOLDER = Path.home() / "AppData" / "LocalLow" / "VRChat" / "VRChat"
MARKS = (b"] Joining wrld_", b"] OnLeftRoom")
CHECK_S = 1.0


class WorldLog:
    def __init__(self, folder=FOLDER, clock=time.monotonic):
        self.folder, self.clock = folder, clock
        self.path, self.place = None, 0
        self.started = False
        self.next = float("-inf")

    def changed(self):
        """Был ли переход с прошлой проверки. Файл смотрим не чаще раза в секунду."""
        if self.clock() < self.next:
            return False
        self.next = self.clock() + CHECK_S
        try:
            return self._read()
        except OSError:             # Журнал удалён или занят: попробуем через секунду.
            return False

    def _read(self):
        path = max(self.folder.glob("output_log_*.txt"), default=None)      # В имени дата запуска игры.
        first, self.started = not self.started, True
        if path is None:
            return False
        if path != self.path:
            # Игра уже шла до нас: её прошлые переходы не важны.
            self.path, self.place = path, path.stat().st_size if first else 0
        if path.stat().st_size <= self.place:
            return False
        with path.open("rb") as file:
            file.seek(self.place)
            fresh = file.read()
        whole = fresh[:fresh.rfind(b"\n") + 1]      # Недописанную строку дочитаем в следующий раз.
        self.place += len(whole)
        return any(mark in whole for mark in MARKS)
