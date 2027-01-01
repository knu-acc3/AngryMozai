"""Окно разметки: послушать фразу и отметить её интонацию. Всё делается и с клавиатуры."""
import winsound

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout

from .samples import SAMPLES, counts, put, waiting
from .tracker import TONES, WORDS
from .ui import Glass, hint

KEYS = "1234567890"


def play(path):
    winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)


def silence():
    winsound.PlaySound(None, 0)


class MarkWindow(Glass):
    def __init__(self, folder=SAMPLES):
        super().__init__("Разметка фраз")
        self.folder, self.path, self.last = folder, None, None
        page = QVBoxLayout(self)
        page.setContentsMargins(20, 10, 20, 20)
        page.setSpacing(14)
        self.progress = hint("")
        page.addWidget(self.progress)
        self.again = self._button("Послушать ещё раз  ·  пробел", self.replay, "wide")
        page.addWidget(self.again)
        grid = QGridLayout()
        grid.setSpacing(8)
        page.addLayout(grid)
        self.tones = {}
        for i, tone in enumerate(TONES):
            self.tones[tone] = self._button("", lambda _=False, t=tone: self.mark(t), "wide")
            grid.addWidget(self.tones[tone], i // 5, i % 5)
            grid.setColumnStretch(i % 5, 1)
        self.note = hint("Отмечайте то, как это звучит, а не смысл слов.")
        page.addWidget(self.note)
        bottom = QHBoxLayout()
        page.addLayout(bottom)
        self.back = self._button("Вернуть прошлую  ·  Z", self.undo)
        self.drop = self._button("Удалить, если не понять  ·  Del", self.delete)
        bottom.addWidget(self.back)
        bottom.addWidget(self.drop)
        bottom.addStretch(1)
        bottom.addWidget(self._button("Папка", self.open_folder))
        self.resize(620, self.sizeHint().height())

    @staticmethod
    def _button(text, action, name=""):
        button = QPushButton(text)
        button.setObjectName(name)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)       # Пробел и цифры всегда достаются окну.
        button.clicked.connect(action)
        return button

    def showEvent(self, event):
        super().showEvent(event)
        self.next()

    def closeEvent(self, event):
        silence()
        self.path = None
        super().closeEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if event.text() and event.text() in KEYS:
            self.mark(TONES[KEYS.index(event.text())])
        elif key == Qt.Key.Key_Space:
            self.replay()
        elif key == Qt.Key.Key_Delete:
            self.delete()
        elif event.nativeVirtualKey() == 0x5A or key == Qt.Key.Key_Z:      # В русской раскладке это «Я».
            self.undo()
        else:
            super().keyPressEvent(event)

    def refresh(self):
        """Новые фразы приходят и при открытом окне."""
        if self.path is None:
            self.next()
        else:
            self._show(len(waiting(self.folder)))

    def next(self, path=None):
        queue = waiting(self.folder)
        fresh = path or (queue[0] if queue else None)
        if fresh and fresh != self.path:
            play(fresh)
        self.path = fresh
        self._show(len(queue))

    def _show(self, left):
        done = counts(self.folder)
        self.progress.setText(f"Осталось {left}, размечено {sum(done.values())}" if left else
                              f"Новых фраз нет, размечено {sum(done.values())}")
        for key, (tone, button) in zip(KEYS, self.tones.items()):
            button.setText(f"{key}  {WORDS[tone]}\n{done[tone]}")
            button.setEnabled(self.path is not None)
        self.again.setEnabled(self.path is not None)
        self.drop.setEnabled(self.path is not None)
        self.back.setEnabled(self.last is not None)

    def _apply(self, change):
        """Файл мог исчезнуть: папку можно чистить и вручную."""
        silence()                   # Windows не даст перенести файл, пока он звучит.
        try:
            return change()
        except OSError as exc:
            self.note.setText(f"Не получилось: {exc.strerror or exc}")
            return None

    def replay(self):
        if self.path:
            play(self.path)

    def mark(self, tone):
        if self.path:
            self.last = self._apply(lambda: put(self.path, tone, self.folder))
            self.next()

    def undo(self):
        if self.last:
            path, self.last = self._apply(lambda: put(self.last, "new", self.folder)), None
            self.next(path)

    def delete(self):
        if self.path:
            self._apply(lambda: self.path.unlink(missing_ok=True))
            self.next()

    def open_folder(self):
        self.folder.mkdir(exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))
