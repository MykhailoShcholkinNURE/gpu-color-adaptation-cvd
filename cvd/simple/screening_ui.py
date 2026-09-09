"""Qt presentation of the screening procedure (logic lives in cvd.screening)."""

import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel,
                               QPushButton, QStackedWidget, QVBoxLayout,
                               QWidget)

from .. import color
from ..screening import CVDStaircase


class StimulusWidget(QWidget):
    """Four dot patches; one is displaced along the confusion line."""

    picked = Signal(int)

    MARGIN, GAP = 10, 16
    BACKDROP = QColor("#8C8C8C")

    def __init__(self, width=720, height=460):
        super().__init__()
        self.setFixedSize(width, height)
        self.setCursor(Qt.PointingHandCursor)
        self._dots = []

    def patch_size(self):
        pw = (self.width() - 2 * self.MARGIN - self.GAP) // 2
        ph = (self.height() - 2 * self.MARGIN - self.GAP) // 2
        return pw, ph

    def build(self, trial, rng, dots_per_patch, jitter):
        pw, ph = self.patch_size()
        self._dots = []
        for patch in range(4):
            px = self.MARGIN + (patch % 2) * (pw + self.GAP)
            py = self.MARGIN + (patch // 2) * (ph + self.GAP)
            col = trial['target'] if patch == trial['target_patch'] \
                else trial['base']
            for _ in range(dots_per_patch):
                r = int(rng.integers(4, 10))
                x = int(rng.integers(px + r, px + pw - r))
                y = int(rng.integers(py + r, py + ph - r))
                # Multiplicative luminance jitter: brightness is useless
                # as a cue, only chromaticity identifies the target.
                lum = 1.0 + rng.uniform(-jitter, jitter)
                c = np.clip(np.asarray(col, dtype=np.float32) * lum, 0, 1)
                self._dots.append((x, y, r, QColor(int(c[0] * 255),
                                                   int(c[1] * 255),
                                                   int(c[2] * 255))))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        # The backdrop stays a fixed neutral grey in any theme: the test
        # measures chromatic thresholds against a controlled background.
        p.fillRect(self.rect(), self.BACKDROP)
        p.setPen(Qt.NoPen)
        for x, y, r, colour in self._dots:
            p.setBrush(QBrush(colour))
            p.drawEllipse(QPoint(x, y), r, r)
        p.end()

    def mousePressEvent(self, event):
        pw, ph = self.patch_size()
        pos = event.position().toPoint()
        col = 0 if pos.x() < self.MARGIN + pw + self.GAP // 2 else 1
        row = 0 if pos.y() < self.MARGIN + ph + self.GAP // 2 else 1
        self.picked.emit(row * 2 + col)


class TestDialog(QDialog):
    """Intro -> staircase trials -> results."""

    applied = Signal()

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.stair = CVDStaircase()
        self.rng = self.stair.rng
        self.result_rec = None

        self.setWindowTitle("Тест колірного зору (скринінг)")
        self.setWindowFlag(Qt.WindowMinimizeButtonHint, True)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_intro())
        self.pages.addWidget(self._build_trial())
        self.results_page = QWidget()
        self.pages.addWidget(self.results_page)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.pages)

    @staticmethod
    def _title(text):
        label = QLabel(text)
        f = label.font()
        f.setPointSize(f.pointSize() + 6)
        f.setBold(True)
        label.setFont(f)
        return label

    def _build_intro(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(24, 24, 24, 24)
        v.setSpacing(12)
        v.addWidget(self._title("Тест колірного зору"))

        text = QLabel(
            "Показуватимуться чотири плями з кольорових точок — одна "
            "відрізняється відтінком.\n"
            "Клацніть по ній. Якщо різниці не видно — натисніть "
            "«Не бачу відмінності».\n\n"
            "Яскравість точок випадкова, тож орієнтуйтесь лише на колір.\n"
            "Три серії, разом 25–35 спроб, близько 2–3 хвилин.\n\n"
            "Фільтр екрана на час тесту вимикається: він змінював би "
            "кольори стимулів.\n"
            "Це скринінг на некаліброваному моніторі, а не медична "
            "діагностика.")
        text.setWordWrap(True)
        v.addWidget(text)
        v.addStretch(1)

        start = QPushButton("Почати тест")
        start.setDefault(True)
        start.clicked.connect(self._start)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(start)
        v.addLayout(row)
        return page

    def _build_trial(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(10)

        self.progress = QLabel("")
        pf = self.progress.font()
        pf.setBold(True)
        self.progress.setFont(pf)
        v.addWidget(self.progress)

        screen = QApplication.primaryScreen().availableGeometry()
        self.stimulus = StimulusWidget(min(720, int(screen.width() * 0.55)),
                                       min(460, int(screen.height() * 0.5)))
        self.stimulus.picked.connect(self._answer)
        v.addWidget(self.stimulus, alignment=Qt.AlignHCenter)

        none_btn = QPushButton("Не бачу відмінності")
        none_btn.clicked.connect(lambda: self._answer(None))
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(none_btn)
        row.addStretch(1)
        v.addLayout(row)
        return page

    def _start(self):
        self.stair.reset()
        self.pages.setCurrentIndex(1)
        self._next_trial()

    def _next_trial(self):
        trial = self.stair.next_trial()
        self.progress.setText(
            f"Серія {trial['axis_idx'] + 1}/3 "
            f"({color.UA_CVD_SHORT[trial['axis']]})   "
            f"спроба {trial['trial']}/{self.stair.MAX_TRIALS}")
        self.stimulus.build(trial, self.rng, self.stair.DOTS_PER_PATCH,
                            self.stair.LUM_JITTER)

    def _answer(self, picked):
        if self.stair.answer(picked) == 'done':
            self._show_results()
        else:
            self._next_trial()

    def _show_results(self):
        cvd_type, severity, alpha, normal, severities = self.stair.result()
        self.result_rec = (cvd_type, severity, alpha)

        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(24, 24, 24, 24)
        v.setSpacing(10)
        v.addWidget(self._title("Результати тесту"))

        rows = "\n".join(
            f"{color.UA_CVD[a]:14s}  поріг {self.stair.thresholds[a]:.3f}   "
            f"ступінь {severities[a]:.2f}" for a in self.stair.AXES)
        table = QLabel(rows)
        table.setFont(QFont("Consolas", 10))
        v.addWidget(table)

        if normal:
            verdict = ("Суттєвих порушень колірного сприйняття не виявлено.\n"
                       "Корекція не потрібна (ступінь 0).")
        else:
            verdict = (f"Найімовірніший тип: {color.UA_CVD[cvd_type]} "
                       f"(ступінь ≈ {severity:.2f}).\n"
                       f"Рекомендовані параметри: ступінь {severity:.2f}, "
                       f"сила корекції α = {alpha:.1f}.")
        label = QLabel(verdict)
        label.setWordWrap(True)
        v.addWidget(label)

        note = QLabel("Результат є орієнтовним скринінгом, "
                      "а не медичним діагнозом.")
        note.setWordWrap(True)
        note.setEnabled(False)
        v.addWidget(note)
        v.addStretch(1)

        row = QHBoxLayout()
        row.addStretch(1)
        again = QPushButton("Пройти ще раз")
        again.clicked.connect(self._start)
        row.addWidget(again)
        close = QPushButton("Закрити")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        apply_btn = QPushButton("Застосувати параметри")
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self._apply)
        row.addWidget(apply_btn)
        v.addLayout(row)

        self.pages.removeWidget(self.results_page)
        self.results_page = page
        self.pages.addWidget(page)
        self.pages.setCurrentWidget(page)

    def _apply(self):
        cvd_type, severity, alpha = self.result_rec
        self.settings.cvd_type = cvd_type
        self.settings.severity = float(severity)
        self.settings.alpha = float(alpha)
        self.settings.setup_done = True
        self.settings.save()
        self.applied.emit()
        self.accept()
