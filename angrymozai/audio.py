"""Два источника звука 16 кГц: процесс VRChat и, по желанию, свой микрофон."""
import threading
import time
import traceback

import numpy as np
import psutil

RATE = 16000
FRAME = 512
STALL_S = 5


def find_vrchat():
    for proc in psutil.process_iter(["name"]):
        if (proc.info["name"] or "").casefold() == "vrchat.exe":
            return proc
    return None


def microphones():
    import capture_system_or_process_audio as cspa
    return {device.name: device.id for device in cspa.input_devices()}


def _read(target, stop, alive=lambda: True, **options):
    import capture_system_or_process_audio as cspa

    mono = cspa.OutputConverter(rate=RATE, channels=1, sample_format="f32")
    with cspa.capture(target, output_converter=mono, **options) as stream:
        check, heard = 0, time.monotonic()
        while not stop.is_set():
            if time.monotonic() >= check:
                if not alive():
                    return
                check = time.monotonic() + 0.5
            out = stream.read(frames=FRAME, timeout_ms=150)
            if out.failure:
                raise OSError(f"WASAPI: {out.failure}")
            if out.blocks:
                heard = time.monotonic()
            elif time.monotonic() - heard > STALL_S:
                raise OSError("Звук перестал приходить")     # Сон ноутбука, смена устройства.
            for block in out.blocks:
                if (block.rate, block.channels, block.sample_format) != (RATE, 1, cspa.SampleType.F32):
                    raise ValueError("Ожидается 16 кГц, моно, float32")
                yield np.frombuffer(block.to_bytes(), dtype=np.float32)


def game_audio(proc, stop):
    """Только то, что проигрывает дерево процесса VRChat. Другого источника взамен нет."""
    import capture_system_or_process_audio as cspa
    target = cspa.process(proc.pid, scope="tree", on_root_exit="stop")
    return _read(target, stop, proc.is_running, silence_on_idle=True)


def mic_audio(name, stop):
    """Выбранный микрофон, а если он отключён, то системный."""
    import capture_system_or_process_audio as cspa
    device = microphones().get(name) if name else None
    return _read(cspa.input_device(device) if device else cspa.microphone(), stop)


class Source:
    """Поток захвата с повтором после ошибки. deliver(chunk) вызывается из этого потока."""

    def __init__(self, kind, deliver, status, log, microphone=""):
        self.kind, self.deliver, self.status, self.log = kind, deliver, status, log
        self.microphone = microphone
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"audio-{kind}", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.5)

    def _open(self):
        if self.kind == "me":
            return mic_audio(self.microphone, self.stop_event)
        proc = find_vrchat()
        return game_audio(proc, self.stop_event) if proc else None

    def _run(self):
        last = None
        while not self.stop_event.is_set():
            try:
                stream = self._open()
                if stream is None:
                    self.status(self.kind, "waiting")
                    self.stop_event.wait(1)
                    continue
                first = True
                for chunk in stream:
                    if first:
                        self.status(self.kind, "listening")
                        first, last = False, None
                    self.deliver(self.kind, chunk)
            except Exception as exc:  # noqa: BLE001 — захват обязан пережить смену устройства.
                if str(exc) != last:
                    self.log(f"[{self.kind}] " + traceback.format_exc())
                    last = str(exc)
                self.status(self.kind, "error")
                self.stop_event.wait(2)
        self.status(self.kind, "off")
