"""Запуск AngryMozai через run.bat. Флаг --preview запрещает отправку в чатбокс."""
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ERR_LOG = ROOT / "logs" / "startup_error.log"


def _report_startup_error() -> None:
    """Пишет traceback в logs/startup_error.log; под pythonw ещё и показывает окно."""
    try:
        ERR_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(ERR_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} ошибка запуска ===\n")
            f.write(traceback.format_exc())
    except Exception:  # noqa: BLE001
        pass
    if sys.stderr is None:  # запуск без консоли (pythonw) — сообщим окном
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None,
                "AngryMozai не смог запуститься.\n\n"
                "Подробности: logs\\startup_error.log",
                "AngryMozai", 0x10,
            )
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    try:
        from angrymozai.app import main
        main()
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        _report_startup_error()
        raise
