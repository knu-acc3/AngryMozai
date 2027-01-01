"""Окно: монохромное стекло, живые голоса и настройки, которые действуют сразу."""
import ctypes
import sys

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (QAbstractButton, QApplication, QButtonGroup, QComboBox, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from .chatbox import label
from .config import ROOT
from .tracker import COLUMNS, WORDS

ICON = ROOT / "assets" / "app.ico"
# Единственный цвет в окне — маленькая точка рядом со словом.
DOTS = {"neutral": "#d8dade", "positive": "#a9cdb9", "enthusiasm": "#dccb9c", "angry": "#d9a29c", "sad": "#a3b4d0",
        "fear": "#b9a9d6", "surprise": "#e0b48c", "disgust": "#b6bd8b", "amused": "#d9a9c4", "tired": "#8d949e"}
SOLID = QColor(17, 17, 19)
TINT = QColor(10, 10, 12, 105)      # Лёгкое затемнение, чтобы текст читался и поверх светлых окон.
STYLE = """
* { font-family: 'Segoe UI Variable Text', 'Segoe UI'; font-size: 10pt; color: rgba(255,255,255,235); }
QLabel { background: transparent; }
QLabel#hint { color: rgba(255,255,255,185); }
QFrame#panel { background: rgba(255,255,255,12); border: 1px solid rgba(255,255,255,22); border-radius: 16px; }
QFrame#segments { background: rgba(255,255,255,14); border: none; border-radius: 9px; }
QPushButton { background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 5px 12px;
              color: rgba(255,255,255,190); }
QPushButton#wide { background: rgba(255,255,255,14); border-radius: 9px; padding: 10px 8px; }
QPushButton#wide:hover { background: rgba(255,255,255,30); }
QPushButton:disabled { color: rgba(255,255,255,80); }
QMessageBox { background: #1b1b1e; }
QMessageBox QPushButton { background: rgba(255,255,255,24); }
QPushButton:hover { color: white; background: rgba(255,255,255,14); }
QPushButton:focus { border-color: rgba(255,255,255,110); }
QPushButton:checked { background: rgba(255,255,255,38); color: white; }
QComboBox { background: rgba(255,255,255,14); border: 1px solid transparent; border-radius: 9px; padding: 6px 12px; }
QComboBox:hover { background: rgba(255,255,255,24); }
QComboBox:focus { border-color: rgba(255,255,255,110); }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background: #1b1b1e; border: 1px solid #333337; selection-background-color: #3a3a3f;
                              outline: none; }
QSlider { background: transparent; min-height: 22px; }
QSlider::groove:horizontal { height: 3px; background: rgba(255,255,255,40); border-radius: 1px; }
QSlider::sub-page:horizontal { background: rgba(255,255,255,200); border-radius: 1px; }
QSlider::handle:horizontal { background: white; width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; }
QToolTip { background: #1b1b1e; color: white; border: 1px solid #333337; padding: 4px; }
"""


def glass(window):
    """Размытый фон Windows 11 за всем окном вместе с заголовком. Возвращает True, если система его дала."""
    if sys.platform != "win32" or QApplication.platformName() != "windows":
        return False
    dwm = ctypes.windll.dwmapi
    handle = ctypes.c_void_p(int(window.winId()))

    def attribute(number, value):
        data = ctypes.c_int(value)
        return dwm.DwmSetWindowAttribute(handle, number, ctypes.byref(data), ctypes.sizeof(data)) == 0

    attribute(20, 1)                        # Тёмный заголовок.
    margins = (ctypes.c_int * 4)(-1, -1, -1, -1)
    if dwm.DwmExtendFrameIntoClientArea(handle, margins) != 0:
        return False
    return attribute(38, 3)                 # Акрил, доступен с Windows 11 22H2.


class VoiceCard(QWidget):
    """Один голос: слово и волна накала за последние секунды."""

    def __init__(self):
        super().__init__()
        self.view = None
        self.levels = [0.0] * COLUMNS
        self.setMinimumSize(190, 148)

    def show_view(self, view):
        self.view = view
        target = view.levels if view else (0.0,) * COLUMNS
        # Плавное движение волны между оценками модели.
        self.levels = [a + 0.35 * (b - a) for a, b in zip(self.levels, target)]
        self.setAccessibleName(f"{label(view.number)} {WORDS[view.tone]}" if view else "нет речи")
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        sheen = QLinearGradient(area.topLeft(), area.bottomLeft())
        sheen.setColorAt(0, QColor(255, 255, 255, 24))
        sheen.setColorAt(1, QColor(255, 255, 255, 8))
        painter.setBrush(sheen)
        painter.setPen(QPen(QColor(255, 255, 255, 26), 1))
        painter.drawRoundedRect(area, 16, 16)

        view = self.view
        quiet = view is None
        text = "тишина" if quiet else WORDS[view.tone]
        painter.setPen(Qt.PenStyle.NoPen)
        if not quiet:
            painter.setBrush(QColor(DOTS[view.tone]))
            painter.drawEllipse(QRectF(18, 27, 7, 7))
        painter.setPen(QColor(255, 255, 255, 110 if quiet else 240))
        font = QFont("Segoe UI Variable Display", 15)
        font.setWeight(QFont.Weight.Normal if quiet else QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.drawText(QRectF(18 if quiet else 33, 14, self.width() - 76, 32),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        if view:
            painter.setPen(QColor(255, 255, 255, 130))
            painter.setFont(QFont("Segoe UI Variable Text", 10))
            name = "я" if view.number == 0 else str(view.number)
            painter.drawText(QRectF(self.width() - 42, 14, 24, 32),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, name)

        painter.setPen(Qt.PenStyle.NoPen)
        top, bottom, side = 56, self.height() - 18, 18
        middle, reach = (top + bottom) / 2, (bottom - top) / 2
        step = (self.width() - 2 * side) / COLUMNS
        thick = min(7.0, step * 0.42)
        for i, level in enumerate(self.levels):
            half = max(thick / 2, level * reach)
            fade = 0.18 if view is None else 0.3 + 0.7 * (i + 1) / COLUMNS
            painter.setBrush(QColor(255, 255, 255, int(235 * fade)))
            x = side + step * i + (step - thick) / 2
            painter.drawRoundedRect(QRectF(x, middle - half, thick, 2 * half), thick / 2, thick / 2)


class Switch(QAbstractButton):
    """Монохромный переключатель с подписью слева."""

    def __init__(self, text):
        super().__init__()
        self.setText(text)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.ring = False           # Рамка фокуса нужна только при работе с клавиатуры.

    def focusInEvent(self, event):
        self.ring = event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.ring = False
        super().focusOutEvent(event)

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self.text()) + 60, 28)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(1 if self.isEnabled() else 0.4)
        on = self.isChecked()
        painter.setPen(QColor(255, 255, 255, 235 if on else 150))
        painter.drawText(QRectF(4, 0, self.width() - 52, self.height()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
        track = QRectF(self.width() - 42, self.height() / 2 - 10.5, 38, 21)
        painter.setBrush(QColor(255, 255, 255, 235) if on else QColor(255, 255, 255, 26))
        painter.setPen(QPen(QColor(255, 255, 255, 235 if on else 70), 1))
        painter.drawRoundedRect(track, 10.5, 10.5)
        if self.ring:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255, 110), 1))
            painter.drawRoundedRect(track.adjusted(-3, -3, 3, 3), 13, 13)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(18, 18, 20) if on else QColor(255, 255, 255, 190))
        painter.drawEllipse(QRectF(track.right() - 18 if on else track.left() + 3, track.top() + 3, 15, 15))


class Choice(QFrame):
    """Сегменты, из которых выбран один."""

    picked = Signal(object)

    def __init__(self, options, current):
        super().__init__()
        self.setObjectName("segments")
        row = QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.group = QButtonGroup(self)
        for text, value in options:
            button = QPushButton(text)
            button.setCheckable(True)
            button.setChecked(value == current)
            button.clicked.connect(lambda _=False, v=value: self.picked.emit(v))
            self.group.addButton(button)
            row.addWidget(button, 1)


def hint(text):
    item = QLabel(text)
    item.setObjectName("hint")
    return item


class Glass(QWidget):
    """Окно на размытом фоне."""

    def __init__(self, title):
        super().__init__()
        self.setWindowTitle(title)
        self.setStyleSheet(STYLE)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.glass = glass(self)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), TINT if self.glass else SOLID)


def ask_consent(parent):
    """Сбор фраз начинаем только после явного ответа, что люди согласны."""
    box = QMessageBox(parent)
    box.setWindowTitle("Сбор фраз")
    box.setText("Голоса из игры будут сохраняться на этот компьютер.")
    box.setInformativeText("Предупредите собеседников и включайте, только если все согласны. Записи никуда не "
                           "отправляются, удалить их можно в любой момент. После перезапуска сбор выключен.")
    yes = box.addButton("Все согласны", QMessageBox.ButtonRole.AcceptRole)
    no = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(no)
    box.setEscapeButton(no)
    box.exec()
    return box.clickedButton() is yes


class MainWindow(Glass):
    changed = Signal(str)       # Имя изменённой настройки.
    forget = Signal()
    collect = Signal(bool)
    mark = Signal()

    def __init__(self, cfg, microphones=(), preview=False):
        super().__init__("AngryMozai")
        self.cfg = cfg
        page = QVBoxLayout(self)
        page.setContentsMargins(20, 10, 20, 20)
        page.setSpacing(14)

        top = QHBoxLayout()
        page.addLayout(top)
        self.status = hint("Загружаю модели…")
        top.addWidget(self.status, 1)
        self.toggle = Switch("Чатбокс")
        self.toggle.setChecked(cfg.chatbox)
        self.toggle.setEnabled(not preview)
        self.toggle.setToolTip("Показывать плашку в VRChat")
        self.toggle.toggled.connect(lambda on: self._set("chatbox", on))
        top.addWidget(self.toggle)

        cards = QHBoxLayout()
        cards.setSpacing(12)
        page.addLayout(cards)
        self.cards = [VoiceCard(), VoiceCard()]
        for card in self.cards:
            cards.addWidget(card)

        self.mic_label, self.mic = hint("Микрофон"), QComboBox()
        self.mic.addItem("Системный по умолчанию", "")
        for name in microphones:
            self.mic.addItem(name, name)
        self.mic.setCurrentIndex(max(0, self.mic.findData(cfg.microphone)))
        self.mic.currentIndexChanged.connect(lambda _: self._set("microphone", self.mic.currentData()))
        self.speed = QSlider(Qt.Orientation.Horizontal)
        self.speed.setRange(1, 30)
        self.speed.setValue(round(cfg.update_s * 10))
        self.speed.setAccessibleName("Скорость обновления чатбокса")
        self.speed.valueChanged.connect(lambda value: self._set("update_s", value / 10))
        self.speed_value = hint("")
        self.speed_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.speed_value.setMinimumWidth(42)
        speed = QHBoxLayout()
        speed.addWidget(self.speed, 1)
        speed.addWidget(self.speed_value)

        self.recorder = Switch("Собирать")
        self.recorder.setToolTip("Сохранять фразы на этот компьютер, чтобы потом улучшить модель")
        self.recorder.toggled.connect(self.collect)
        self.marking = QPushButton()
        self.marking.setToolTip("Послушать сохранённые фразы и отметить интонацию")
        self.marking.clicked.connect(self.mark)
        phrases = QHBoxLayout()
        phrases.addWidget(self.recorder)
        phrases.addStretch(1)
        phrases.addWidget(self.marking)

        panel = QFrame()
        panel.setObjectName("panel")
        page.addWidget(panel)
        grid = QGridLayout(panel)
        grid.setContentsMargins(18, 16, 18, 16)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        rows = (
            (hint("Слушать"), self._choice("source", (("Собеседники", "others"), ("Я", "me"), ("Все", "all")))),
            (self.mic_label, self.mic),
            (hint("Голосов"), self._choice("voices", (("Один", 1), ("Два", 2)))),
            (hint("Плашка"), self._choice("style", (("График", "graph"), ("Слова", "text")))),
            (hint("Обновление"), speed),
            (hint("Фразы"), phrases),
        )
        for i, (name, item) in enumerate(rows):
            grid.addWidget(name, i, 0)
            if isinstance(item, QHBoxLayout):
                grid.addLayout(item, i, 1)
            else:
                grid.addWidget(item, i, 1)

        bottom = QHBoxLayout()
        page.addLayout(bottom)
        self.note = hint("")
        self.note.setWordWrap(True)
        bottom.addWidget(self.note, 1)
        clear = QPushButton("Забыть голоса")
        clear.setToolTip("Начать счёт людей заново")
        clear.clicked.connect(self.forget)
        bottom.addWidget(clear)
        page.addStretch(1)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setFocus()
        self._refresh()
        self.show_state([])
        self.show_waiting(0)
        self.resize(470, self.sizeHint().height())

    def _choice(self, name, options):
        widget = Choice(options, getattr(self.cfg, name))
        widget.picked.connect(lambda value: self._set(name, value))
        return widget

    def _set(self, name, value):
        setattr(self.cfg, name, value)
        self._refresh()
        self.changed.emit(name)

    def _refresh(self):
        self.speed_value.setText(f"{self.cfg.update_s:.1f} с".replace(".", ","))
        uses_mic = self.cfg.source != "others"
        self.mic_label.setVisible(uses_mic)
        self.mic.setVisible(uses_mic)
        self.cards[1].setVisible(self.cfg.voices == 2)

    def show_waiting(self, count):
        self.marking.setText(f"Разметить: {count}" if count else "Разметить")

    def show_state(self, views):
        for i, card in enumerate(self.cards):
            card.show_view(views[i] if i < len(views) else None)
