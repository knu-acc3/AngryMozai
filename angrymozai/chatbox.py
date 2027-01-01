"""Плашка для чатбокса VRChat и её отправка по OSC. Слова разговора сюда не попадают."""
import socket
import time

from pythonosc.osc_message_builder import OscMessageBuilder

from .tracker import ME, WORDS

NUMBERS = "①②③④⑤⑥⑦⑧"
BARS = "▁▂▃▄▅▆▇█"
LIMIT = 144         # Столько символов принимает чатбокс.


def graph(levels):
    return "".join(BARS[min(len(BARS) - 1, int(max(0.0, x) * len(BARS)))] for x in levels)


def label(number):
    return "я" if number == ME else NUMBERS[number - 1]


def compose(views, style):
    lines = []
    for view in views:
        lines.append(f"{label(view.number)} {WORDS[view.tone]}")
        if style == "graph":
            lines.append(graph(view.levels))
    return "\n".join(lines)[:LIMIT]


def packet(text):
    builder = OscMessageBuilder(address="/chatbox/input")
    builder.add_arg(text)
    builder.add_arg(True)     # Сразу отправить, не открывая клавиатуру.
    builder.add_arg(False)    # Без звука уведомления.
    return builder.build().dgram


class Chatbox:
    """Всегда шлёт только самое свежее состояние, не чаще заданной паузы."""

    REPEAT_S = 3.0      # Неизменную плашку повторяем, чтобы она не погасла.

    def __init__(self, cfg, clock=time.monotonic):
        self.cfg, self.clock = cfg, clock
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.text = ""
        self.sent = float("-inf")
        self.error = None

    def tick(self, views):
        text = compose(views, self.cfg.style) if self.cfg.chatbox else ""
        now = self.clock()
        if now - self.sent < self.cfg.update_s:
            return
        if text == self.text and (not text or now - self.sent < self.REPEAT_S):
            return
        self._send(text)
        self.sent = now

    def _send(self, text):
        try:
            self.sock.sendto(packet(text), ("127.0.0.1", self.cfg.osc_port))
            self.text, self.error = text, None
        except OSError as exc:
            self.error = str(exc)

    def close(self):
        if self.text:
            self._send("")
        self.sock.close()
