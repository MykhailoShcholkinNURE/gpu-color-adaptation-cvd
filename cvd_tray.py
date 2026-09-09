"""Simple user mode: a tray application over the CVD adaptation engine.

The window-based workbench (gui_app_comparison.py) is the research
front-end. This one is the everyday tool: it lives in the notification
area, keeps the screen filter one click (or one hotkey) away, and stores
the personal profile produced by the screening test.

Qt (PySide6) is used rather than Tk because the notification area, the
per-monitor DPI handling and the native menus are all built in.
"""

import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import threading

# Per-monitor DPI awareness must be claimed before anything else touches
# it: OpenCV (pulled in by the engine) settles for system awareness, and
# Qt then cannot upgrade it, which leaves the interface bitmap-stretched
# on a scaled display.
if sys.platform == 'win32':
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)
    except Exception:
        pass

import numpy as np
from PySide6.QtCore import (QObject, QPoint, QRect, Qt, QTimer, Signal)
from PySide6.QtGui import (QAction, QActionGroup, QBrush, QColor, QCursor,
                           QFont, QIcon, QPainter, QPen, QPixmap)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMenu, QMessageBox, QPushButton, QSlider,
                               QStackedWidget, QSystemTrayIcon, QVBoxLayout,
                               QWidget)

import cvd_core as core

APP_NAME = "Колірна адаптація"
HOTKEY_TEXT = "Ctrl+Alt+C"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "CVDColorAdapt"

ALPHA_PRESETS = [("Слабка", 0.6), ("Помірна", 1.0), ("Сильна", 1.6)]


# ---------------------------------------------------------------------------
# Windows integration
# ---------------------------------------------------------------------------
def autostart_command():
    if getattr(sys, 'frozen', False):
        return f'"{sys.executable}"'
    exe = sys.executable
    # pythonw keeps the console window from flashing on every login.
    if exe.lower().endswith("python.exe"):
        alt = exe[:-len("python.exe")] + "pythonw.exe"
        if os.path.exists(alt):
            exe = alt
    return f'"{exe}" "{os.path.abspath(__file__)}"'


def autostart_enabled():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            value, _ = winreg.QueryValueEx(key, RUN_VALUE)
        return bool(value)
    except Exception:
        return False


def set_autostart(enabled):
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                            winreg.KEY_SET_VALUE) as key:
            if enabled:
                winreg.SetValueEx(key, RUN_VALUE, 0, winreg.REG_SZ,
                                  autostart_command())
            else:
                try:
                    winreg.DeleteValue(key, RUN_VALUE)
                except FileNotFoundError:
                    pass
        return True
    except Exception as e:
        core.log(f"autostart change failed: {e}")
        return False


class HotkeyThread(threading.Thread):
    """Global hotkey via RegisterHotKey and a private message loop.

    A thread-local loop keeps the hotkey working regardless of which
    window has focus, and needs no window of its own.
    """

    WM_HOTKEY, WM_QUIT = 0x0312, 0x0012
    MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x0001, 0x0002, 0x4000
    VK_C = 0x43

    def __init__(self, on_pressed):
        super().__init__(daemon=True)
        self.on_pressed = on_pressed
        self._tid = None
        self.registered = False

    def run(self):
        user32 = ctypes.windll.user32
        self._tid = ctypes.windll.kernel32.GetCurrentThreadId()
        mods = self.MOD_CONTROL | self.MOD_ALT | self.MOD_NOREPEAT
        if not user32.RegisterHotKey(None, 1, mods, self.VK_C):
            core.log("hotkey registration failed (already taken?)")
            return
        self.registered = True
        msg = wt.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == self.WM_HOTKEY:
                self.on_pressed()
        user32.UnregisterHotKey(None, 1)

    def stop(self):
        if self._tid:
            ctypes.windll.user32.PostThreadMessageW(self._tid, self.WM_QUIT,
                                                    0, 0)


def keep_above_filter(widget, screen_filter):
    """Make a front-end window usable while the filter overlay is up.

    The overlay is fullscreen and topmost, so a normal window would be
    hidden behind it; excluding this one from capture (and telling the
    filter to stay below it) keeps it readable and clickable.
    """
    if sys.platform != 'win32':
        return
    try:
        hwnd = int(widget.winId())
        core.exclude_from_capture(hwnd, click_through=False)
        screen_filter.panel_hwnd = hwnd
    except Exception as e:
        core.log(f"panel exclusion failed: {e}")


# ---------------------------------------------------------------------------
# Icon
# ---------------------------------------------------------------------------
def make_icon(active):
    """Tray icon: split disc, struck through when the filter is off.

    State is carried by the slash as well as by colour - a colour-vision
    tool must not encode its own status in colour alone.
    """
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)

    left = QColor("#D64545") if active else QColor("#9AA0A6")
    right = QColor("#3FA34D") if active else QColor("#6B7075")
    rect = QRect(6, 6, 52, 52)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(left))
    p.drawPie(rect, 90 * 16, 180 * 16)
    p.setBrush(QBrush(right))
    p.drawPie(rect, -90 * 16, 180 * 16)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor("#F5F5F5"), 5))
    p.drawEllipse(rect)
    if not active:
        p.setPen(QPen(QColor("#F5F5F5"), 8, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(16, 48, 48, 16)
        p.setPen(QPen(QColor("#2B2F33"), 4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(16, 48, 48, 16)
    p.end()
    return QIcon(pix)


# ---------------------------------------------------------------------------
# Screening test
# ---------------------------------------------------------------------------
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
    """Intro -> staircase trials -> results, over core.CVDStaircase."""

    applied = Signal()

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.stair = core.CVDStaircase()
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

    # -- pages ---------------------------------------------------------
    def _build_intro(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(24, 24, 24, 24)
        v.setSpacing(12)

        title = QLabel("Тест колірного зору")
        f = title.font()
        f.setPointSize(f.pointSize() + 6)
        f.setBold(True)
        title.setFont(f)
        v.addWidget(title)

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

    # -- flow ----------------------------------------------------------
    def _start(self):
        self.stair.reset()
        self.pages.setCurrentIndex(1)
        self._next_trial()

    def _next_trial(self):
        trial = self.stair.next_trial()
        self.progress.setText(
            f"Серія {trial['axis_idx'] + 1}/3 "
            f"({core.UA_CVD_SHORT[trial['axis']]})   "
            f"спроба {trial['trial']}/{self.stair.MAX_TRIALS}")
        self.stimulus.build(trial, self.rng, self.stair.DOTS_PER_PATCH,
                            self.stair.LUM_JITTER)

    def _answer(self, picked):
        state = self.stair.answer(picked)
        if state == 'done':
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

        title = QLabel("Результати тесту")
        f = title.font()
        f.setPointSize(f.pointSize() + 6)
        f.setBold(True)
        title.setFont(f)
        v.addWidget(title)

        rows = "\n".join(
            f"{core.UA_CVD[a]:14s}  поріг {self.stair.thresholds[a]:.3f}   "
            f"ступінь {severities[a]:.2f}" for a in self.stair.AXES)
        table = QLabel(rows)
        table.setFont(QFont("Consolas", 10))
        v.addWidget(table)

        if normal:
            verdict = ("Суттєвих порушень колірного сприйняття не виявлено.\n"
                       "Корекція не потрібна (ступінь 0).")
        else:
            verdict = (f"Найімовірніший тип: {core.UA_CVD[cvd_type]} "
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


# ---------------------------------------------------------------------------
# Settings window
# ---------------------------------------------------------------------------
class SettingsWindow(QWidget):
    """Everything the filter reads, in one panel; changes apply live."""

    changed = Signal()
    test_requested = Signal()

    def __init__(self, settings, screen_filter):
        super().__init__()
        self.settings = settings
        self.filter = screen_filter
        self._loading = False

        self.setWindowTitle(f"{APP_NAME} — налаштування")
        self.setWindowIcon(make_icon(True))
        self.setMinimumWidth(430)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)
        root.addWidget(self._vision_group())
        root.addWidget(self._correction_group())
        root.addWidget(self._system_group())

        self.status = QLabel("Фільтр вимкнено.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        row = QHBoxLayout()
        row.addStretch(1)
        close = QPushButton("Закрити")
        close.clicked.connect(self.hide)
        row.addWidget(close)
        root.addLayout(row)

        self._load()

    # -- groups --------------------------------------------------------
    def _vision_group(self):
        box = QGroupBox("Зір користувача")
        form = QFormLayout(box)

        self.type_combo = QComboBox()
        for t in core.CVD_TYPES:
            self.type_combo.addItem(core.UA_CVD[t], t)
        self.type_combo.currentIndexChanged.connect(self._store)
        form.addRow("Тип порушення:", self.type_combo)

        self.severity = QSlider(Qt.Horizontal)
        self.severity.setRange(0, 100)
        self.severity.valueChanged.connect(self._store)
        self.severity_label = QLabel("1.00")
        form.addRow("Ступінь:", self._with_label(self.severity,
                                                 self.severity_label))

        test_btn = QPushButton("Пройти тест колірного зору…")
        test_btn.clicked.connect(self.test_requested.emit)
        form.addRow("", test_btn)
        return box

    def _correction_group(self):
        box = QGroupBox("Корекція")
        form = QFormLayout(box)

        self.alpha = QSlider(Qt.Horizontal)
        self.alpha.setRange(0, 250)
        self.alpha.valueChanged.connect(self._store)
        self.alpha_label = QLabel("1.00")
        form.addRow("Сила α:", self._with_label(self.alpha, self.alpha_label))

        self.auto_alpha = QCheckBox("Підбирати автоматично за вмістом екрана")
        self.auto_alpha.toggled.connect(self._store)
        form.addRow("", self.auto_alpha)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(core.MODES)
        self.mode_combo.currentIndexChanged.connect(self._store)
        form.addRow("Режим:", self.mode_combo)

        self.clahe = QCheckBox("Локальний контраст (CLAHE, потребує GPU)")
        self.clahe.setEnabled(core.CLAHE_KERNEL is not None)
        self.clahe.toggled.connect(self._store)
        form.addRow("", self.clahe)

        self.modulate = QCheckBox("Часова модуляція (мерехтіння сплутаних "
                                  "кольорів)")
        self.modulate.toggled.connect(self._store)
        form.addRow("", self.modulate)

        self.mod_freq = QSlider(Qt.Horizontal)
        self.mod_freq.setRange(5, 40)          # 0.5 .. 4.0 Hz
        self.mod_freq.valueChanged.connect(self._store)
        self.mod_freq_label = QLabel("2.0 Гц")
        form.addRow("Частота:", self._with_label(self.mod_freq,
                                                 self.mod_freq_label))
        return box

    def _system_group(self):
        box = QGroupBox("Система")
        form = QFormLayout(box)

        row = QHBoxLayout()
        self.monitor_combo = QComboBox()
        self.monitor_combo.currentIndexChanged.connect(self._store)
        row.addWidget(self.monitor_combo, 1)
        refresh = QPushButton("⟳")
        refresh.setFixedWidth(34)
        refresh.setToolTip("Оновити список моніторів")
        refresh.clicked.connect(self.refresh_monitors)
        row.addWidget(refresh)
        holder = QWidget()
        holder.setLayout(row)
        form.addRow("Монітор:", holder)

        self.cursor = QCheckBox("Малювати курсор (DXGI його не захоплює)")
        self.cursor.toggled.connect(self._store)
        form.addRow("", self.cursor)

        self.autostart = QCheckBox("Запускати разом із Windows")
        self.autostart.toggled.connect(self._toggle_autostart)
        form.addRow("", self.autostart)

        form.addRow("Гаряча клавіша:", QLabel(f"{HOTKEY_TEXT} — "
                                              f"увімкнути/вимкнути фільтр"))
        form.addRow("Обчислення:", QLabel(core.GPU_MESSAGE))
        return box

    @staticmethod
    def _with_label(slider, label):
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        label.setFixedWidth(56)
        row.addWidget(slider, 1)
        row.addWidget(label)
        return holder

    # -- state ---------------------------------------------------------
    def refresh_monitors(self):
        current = self.monitor_combo.currentIndex()
        self._loading = True
        self.monitor_combo.clear()
        self.monitor_combo.addItems(core.monitor_labels())
        if 0 <= current < self.monitor_combo.count():
            self.monitor_combo.setCurrentIndex(current)
        self._loading = False

    def _load(self):
        self._loading = True
        s = self.settings
        idx = self.type_combo.findData(s.cvd_type)
        self.type_combo.setCurrentIndex(max(0, idx))
        self.severity.setValue(int(round(float(s.severity) * 100)))
        self.alpha.setValue(int(round(float(s.alpha) * 100)))
        self.auto_alpha.setChecked(bool(s.auto_alpha))
        self.mode_combo.setCurrentText(s.mode)
        self.clahe.setChecked(bool(s.clahe) and core.CLAHE_KERNEL is not None)
        self.modulate.setChecked(bool(s.modulate))
        self.mod_freq.setValue(int(round(float(s.mod_freq) * 10)))
        self.monitor_combo.clear()
        self.monitor_combo.addItems(core.monitor_labels())
        if 0 <= int(s.monitor_idx) < self.monitor_combo.count():
            self.monitor_combo.setCurrentIndex(int(s.monitor_idx))
        self.cursor.setChecked(bool(s.cursor))
        self.autostart.setChecked(autostart_enabled())
        self._loading = False
        self._update_labels()

    def _update_labels(self):
        self.severity_label.setText(f"{self.severity.value() / 100:.2f}")
        self.alpha_label.setText(f"{self.alpha.value() / 100:.2f}")
        self.mod_freq_label.setText(f"{self.mod_freq.value() / 10:.1f} Гц")
        self.alpha.setEnabled(not self.auto_alpha.isChecked())
        self.mod_freq.setEnabled(self.modulate.isChecked())

    def _store(self):
        self._update_labels()
        if self._loading:
            return
        s = self.settings
        s.cvd_type = self.type_combo.currentData()
        s.severity = self.severity.value() / 100
        s.alpha = self.alpha.value() / 100
        s.auto_alpha = self.auto_alpha.isChecked()
        s.mode = self.mode_combo.currentText()
        s.clahe = self.clahe.isChecked()
        s.modulate = self.modulate.isChecked()
        s.mod_freq = self.mod_freq.value() / 10
        s.cursor = self.cursor.isChecked()
        s.monitor_idx = max(0, self.monitor_combo.currentIndex())
        s.save()
        self.changed.emit()

    def _toggle_autostart(self, enabled):
        if self._loading:
            return
        if not set_autostart(enabled):
            QMessageBox.warning(self, APP_NAME,
                                "Не вдалося змінити автозапуск у реєстрі.")

    def set_status(self, text):
        self.status.setText(text)

    def showEvent(self, event):
        super().showEvent(event)
        self._load()
        keep_above_filter(self, self.filter)

    def closeEvent(self, event):
        # Closing the panel must not close the application: the tray icon
        # stays, which is the whole point of the simple mode.
        event.ignore()
        self.hide()


# ---------------------------------------------------------------------------
# Tray application
# ---------------------------------------------------------------------------
class FilterBridge(QObject):
    """Marshals filter-thread callbacks onto the GUI thread."""

    status = Signal(str)
    stopped = Signal()
    alpha = Signal(float)
    hotkey = Signal()


class TrayApp(QObject):

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.settings = core.Settings()

        self.bridge = FilterBridge()
        self.filter = core.ScreenFilter(
            self.settings,
            on_status=self.bridge.status.emit,
            on_stopped=self.bridge.stopped.emit,
            on_alpha=self.bridge.alpha.emit)
        self.bridge.status.connect(self._on_status)
        self.bridge.stopped.connect(self._on_stopped)
        self.bridge.alpha.connect(self._on_alpha)
        # Queued signal, not QTimer: a timer started from the hotkey
        # thread is not delivered reliably to the GUI thread.
        self.bridge.hotkey.connect(self.toggle_filter)

        self.settings_window = SettingsWindow(self.settings, self.filter)
        self.settings_window.changed.connect(self._sync_menu)
        self.settings_window.test_requested.connect(self.open_test)
        self.test_dialog = None

        self.tray = QSystemTrayIcon(make_icon(False))
        self.tray.setToolTip(f"{APP_NAME} — фільтр вимкнено")
        self.tray.activated.connect(self._on_activated)
        self._build_menu()
        self.tray.show()

        self.hotkey = HotkeyThread(self.bridge.hotkey.emit)
        self.hotkey.start()

        if not self.settings.setup_done:
            QTimer.singleShot(400, self.first_run)
        elif self.settings.start_filter_on_launch:
            QTimer.singleShot(600, self.start_filter)

    # -- menu ----------------------------------------------------------
    def _build_menu(self):
        self.menu = QMenu()

        self.header = QAction("Фільтр вимкнено")
        self.header.setEnabled(False)
        self.menu.addAction(self.header)

        self.toggle_action = QAction(f"Увімкнути фільтр\t{HOTKEY_TEXT}")
        self.toggle_action.triggered.connect(self.toggle_filter)
        self.menu.addAction(self.toggle_action)
        self.menu.addSeparator()

        type_menu = self.menu.addMenu("Тип порушення зору")
        self.type_group = QActionGroup(self)
        self.type_actions = {}
        for t in core.CVD_TYPES:
            act = QAction(core.UA_CVD[t], self.type_group, checkable=True)
            act.triggered.connect(lambda _=False, tt=t: self._set_type(tt))
            type_menu.addAction(act)
            self.type_actions[t] = act

        gain_menu = self.menu.addMenu("Сила корекції")
        self.gain_group = QActionGroup(self)
        self.gain_actions = {}
        for name, value in ALPHA_PRESETS:
            act = QAction(f"{name} (α = {value})", self.gain_group,
                          checkable=True)
            act.triggered.connect(lambda _=False, v=value: self._set_alpha(v))
            gain_menu.addAction(act)
            self.gain_actions[name] = act
        self.auto_action = QAction("Автоматично за вмістом екрана",
                                   self.gain_group, checkable=True)
        self.auto_action.triggered.connect(self._set_auto_alpha)
        gain_menu.addAction(self.auto_action)

        self.menu.addSeparator()
        test_action = QAction("Пройти тест колірного зору…")
        test_action.triggered.connect(self.open_test)
        self.menu.addAction(test_action)

        settings_action = QAction("Налаштування…")
        settings_action.triggered.connect(self.open_settings)
        self.menu.addAction(settings_action)

        advanced_action = QAction("Розширений режим (порівняння 2×2)…")
        advanced_action.triggered.connect(self.open_advanced)
        self.menu.addAction(advanced_action)

        self.menu.addSeparator()
        self.autostart_action = QAction("Запускати разом із Windows",
                                        checkable=True)
        self.autostart_action.setChecked(autostart_enabled())
        self.autostart_action.triggered.connect(self._toggle_autostart)
        self.menu.addAction(self.autostart_action)

        quit_action = QAction("Вихід")
        quit_action.triggered.connect(self.quit)
        self.menu.addAction(quit_action)

        self.tray.setContextMenu(self.menu)
        self._sync_menu()

    def _sync_menu(self):
        s = self.settings
        running = self.filter.running
        self.header.setText("Фільтр активний" if running
                            else "Фільтр вимкнено")
        self.toggle_action.setText(
            f"{'Вимкнути' if running else 'Увімкнути'} фільтр\t{HOTKEY_TEXT}")
        act = self.type_actions.get(s.cvd_type)
        if act:
            act.setChecked(True)
        if s.auto_alpha:
            self.auto_action.setChecked(True)
        else:
            for name, value in ALPHA_PRESETS:
                self.gain_actions[name].setChecked(
                    abs(float(s.alpha) - value) < 0.05)
        self.tray.setIcon(make_icon(running))
        state = "активний" if running else "вимкнено"
        self.tray.setToolTip(
            f"{APP_NAME} — фільтр {state}\n"
            f"{core.UA_CVD[s.cvd_type]}, ступінь {float(s.severity):.2f}, "
            f"α {float(s.alpha):.2f}")

    def _on_activated(self, reason):
        if reason == QSystemTrayIcon.Trigger:
            self.menu.popup(QCursor.pos())
        elif reason == QSystemTrayIcon.DoubleClick:
            self.open_settings()

    # -- actions -------------------------------------------------------
    def toggle_filter(self):
        if self.filter.running:
            self.stop_filter()
        else:
            self.start_filter()

    def start_filter(self):
        self.filter.start()
        self.settings.start_filter_on_launch = True
        self.settings.save()
        self._sync_menu()
        self.tray.showMessage(APP_NAME,
                              f"Фільтр увімкнено · {core.UA_CVD[self.settings.cvd_type]}"
                              f" · {HOTKEY_TEXT} — вимкнути",
                              make_icon(True), 2500)

    def stop_filter(self):
        self.filter.stop()
        self.settings.start_filter_on_launch = False
        self.settings.save()

    def _on_status(self, text):
        self.settings_window.set_status(text)

    def _on_stopped(self):
        self._sync_menu()

    def _on_alpha(self, value):
        self.settings_window._load()
        self._sync_menu()

    def _set_type(self, cvd_type):
        self.settings.cvd_type = cvd_type
        self.settings.save()
        self._sync_menu()

    def _set_alpha(self, value):
        self.settings.alpha = float(value)
        self.settings.auto_alpha = False
        self.settings.save()
        self._sync_menu()

    def _set_auto_alpha(self):
        self.settings.auto_alpha = True
        self.settings.save()
        self._sync_menu()

    def _toggle_autostart(self, checked):
        if not set_autostart(checked):
            self.autostart_action.setChecked(autostart_enabled())

    def open_settings(self):
        self.settings_window.show()
        self.settings_window.raise_()
        self.settings_window.activateWindow()

    def open_test(self):
        # The test measures chromatic thresholds, so the screen must show
        # unmodified colours while it runs.
        was_running = self.filter.running
        if was_running:
            self.stop_filter()
        if self.test_dialog is None:
            self.test_dialog = TestDialog(self.settings)
            self.test_dialog.applied.connect(self._after_test)
        self.test_dialog.show()
        self.test_dialog.raise_()
        self.test_dialog.activateWindow()

    def _after_test(self):
        self._sync_menu()
        self.settings_window._load()
        self.tray.showMessage(
            APP_NAME,
            f"Профіль оновлено: {core.UA_CVD[self.settings.cvd_type]}, "
            f"ступінь {float(self.settings.severity):.2f}",
            make_icon(True), 3000)

    def open_advanced(self):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "gui_app_comparison.py")
        try:
            subprocess.Popen([sys.executable, script],
                             cwd=os.path.dirname(script))
        except Exception as e:
            QMessageBox.warning(None, APP_NAME,
                                f"Не вдалося запустити розширений режим:\n{e}")

    def first_run(self):
        box = QMessageBox()
        box.setWindowTitle(APP_NAME)
        box.setIcon(QMessageBox.Question)
        box.setText("Налаштуємо фільтр під ваш зір?")
        box.setInformativeText(
            "Тест займає 2–3 хвилини і визначає тип та ступінь порушення.\n"
            "Можна також обрати тип вручну в налаштуваннях.")
        test_btn = box.addButton("Пройти тест", QMessageBox.AcceptRole)
        manual_btn = box.addButton("Обрати вручну", QMessageBox.ActionRole)
        box.addButton("Пізніше", QMessageBox.RejectRole)
        box.exec()

        self.settings.setup_done = True
        self.settings.save()
        if box.clickedButton() is test_btn:
            self.open_test()
        elif box.clickedButton() is manual_btn:
            self.open_settings()

    def quit(self):
        self.filter.stop()
        self.hotkey.stop()
        self.settings.save()
        self.tray.hide()
        self.app.quit()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    # Closing the settings window must leave the app alive in the tray.
    app.setQuitOnLastWindowClosed(False)

    if not QSystemTrayIcon.isSystemTrayAvailable():
        QMessageBox.critical(None, APP_NAME,
                             "Область сповіщень недоступна у цій системі.")
        return 1

    tray = TrayApp(app)          # noqa: F841  (kept alive by the event loop)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
