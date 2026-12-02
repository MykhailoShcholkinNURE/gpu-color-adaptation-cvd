"""Simple mode: the everyday tray application.

The workbench (cvd.full) is the research front-end. This one lives in
the notification area, keeps the screen filter one click or one hotkey
away, and stores the personal profile produced by the screening test.

Qt is used rather than Tk because the notification area, per-monitor DPI
handling and native menus are all built in.
"""

import os
import subprocess
import sys

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QCursor
from PySide6.QtWidgets import (QApplication, QMenu, QMessageBox,
                               QSystemTrayIcon)

from .. import capture, color, gpu
from ..screen_filter import ScreenFilter
from ..settings import Settings
from .icons import make_icon
from .screening_ui import TestDialog
from .settings_window import APP_NAME, SettingsWindow
from .system import (HOTKEY_TEXT, HotkeyThread, autostart_enabled,
                     keep_above_filter, refresh_autostart, set_autostart)

ALPHA_PRESETS = (("Слабка", 0.6), ("Помірна", 1.0), ("Сильна", 1.6))
SEVERITY_PRESETS = (("Легкий (0.25)", 0.25), ("Помірний (0.50)", 0.50),
                    ("Виражений (0.75)", 0.75), ("Повний (1.00)", 1.0))


class FilterBridge(QObject):
    """Marshals filter- and hotkey-thread callbacks onto the GUI thread."""

    status = Signal(str)
    stopped = Signal()
    alpha = Signal(float)
    hotkey = Signal()


class TrayApp(QObject):

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.settings = Settings()

        self.bridge = FilterBridge()
        self.filter = ScreenFilter(
            self.settings,
            on_status=self.bridge.status.emit,
            on_stopped=self.bridge.stopped.emit,
            on_alpha=self.bridge.alpha.emit)
        self.bridge.status.connect(self._on_status)
        self.bridge.stopped.connect(self._on_filter_stopped)
        self.bridge.alpha.connect(self._on_alpha)
        # Queued signal, not QTimer: a timer started from the hotkey
        # thread is not delivered reliably to the GUI thread.
        self.bridge.hotkey.connect(self.toggle_filter)

        self.settings_window = SettingsWindow(self.settings, self.filter)
        self.settings_window.changed.connect(self._sync)
        self.settings_window.test_requested.connect(self.open_test)
        self.test_dialog = None

        self.tray = QSystemTrayIcon(make_icon(False))
        self.tray.activated.connect(self._on_activated)
        self._build_menu()
        self.tray.show()

        self.hotkey = HotkeyThread(self.bridge.hotkey.emit)
        self.hotkey.start()
        refresh_autostart()

        if not self.settings.setup_done:
            QTimer.singleShot(400, self.first_run)
        elif self.settings.start_filter_on_launch:
            QTimer.singleShot(600, self.start_filter)

    # -- menu ----------------------------------------------------------
    def _build_menu(self):
        self.menu = QMenu()

        self.header = QAction("Фільтр вимкнено", self)
        self.header.setEnabled(False)
        self.menu.addAction(self.header)

        self.toggle_action = QAction(f"Увімкнути фільтр\t{HOTKEY_TEXT}", self)
        self.toggle_action.triggered.connect(self.toggle_filter)
        self.menu.addAction(self.toggle_action)
        self.menu.addSeparator()

        type_menu = self.menu.addMenu("Тип порушення зору")
        group = QActionGroup(self)
        self.type_actions = {}
        for t in color.CVD_TYPES:
            act = QAction(color.UA_CVD[t], group, checkable=True)
            act.triggered.connect(lambda _=False, tt=t: self._set('cvd_type',
                                                                  tt))
            type_menu.addAction(act)
            self.type_actions[t] = act

        gain_menu = self.menu.addMenu("Сила корекції")
        gain_group = QActionGroup(self)
        self.gain_actions = {}
        for name, value in ALPHA_PRESETS:
            act = QAction(f"{name} (α = {value})", gain_group, checkable=True)
            act.triggered.connect(lambda _=False, v=value: self._set_alpha(v))
            gain_menu.addAction(act)
            self.gain_actions[name] = act
        self.auto_action = QAction("Автоматично за вмістом екрана",
                                   gain_group, checkable=True)
        self.auto_action.triggered.connect(
            lambda: self._set('auto_alpha', True))
        gain_menu.addAction(self.auto_action)

        self.monitor_menu = self.menu.addMenu("Монітор")
        self._fill_monitor_menu()

        self._build_demo_menu()

        self.menu.addSeparator()
        test_action = QAction("Пройти тест колірного зору…", self)
        test_action.triggered.connect(self.open_test)
        self.menu.addAction(test_action)

        settings_action = QAction("Налаштування…", self)
        settings_action.triggered.connect(self.open_settings)
        self.menu.addAction(settings_action)

        advanced_action = QAction("Розширений режим (порівняння 2×2)…", self)
        advanced_action.triggered.connect(self.open_advanced)
        self.menu.addAction(advanced_action)

        self.menu.addSeparator()
        self.autostart_action = QAction("Запускати разом із Windows", self,
                                        checkable=True)
        self.autostart_action.setChecked(autostart_enabled())
        self.autostart_action.triggered.connect(self._toggle_autostart)
        self.menu.addAction(self.autostart_action)

        quit_action = QAction("Вихід", self)
        quit_action.triggered.connect(self.quit)
        self.menu.addAction(quit_action)

        self.tray.setContextMenu(self.menu)
        self._sync()

    def _fill_monitor_menu(self):
        """Rebuild the display list; it changes when monitors are plugged."""
        self.monitor_menu.clear()
        self.monitor_group = QActionGroup(self.monitor_menu)
        self.monitor_actions = []
        for i, label in enumerate(capture.monitor_labels()):
            act = QAction(label, self.monitor_group, checkable=True)
            act.triggered.connect(
                lambda _=False, idx=i: self._set_monitor(idx))
            self.monitor_menu.addAction(act)
            self.monitor_actions.append(act)
        self.monitor_menu.addSeparator()
        refresh = QAction("Оновити список", self.monitor_menu)
        refresh.triggered.connect(self.refresh_monitors)
        self.monitor_menu.addAction(refresh)

    def _build_demo_menu(self):
        """Modes for demonstrations: simulation, verification, severity."""
        demo = self.menu.addMenu("Демонстраційні режими")

        mode_menu = demo.addMenu("Режим показу")
        mode_group = QActionGroup(self)
        self.mode_actions = {}
        for m in color.MODES:
            act = QAction(m, mode_group, checkable=True)
            act.triggered.connect(lambda _=False, mm=m: self._set('mode', mm))
            mode_menu.addAction(act)
            self.mode_actions[m] = act

        sev_menu = demo.addMenu("Ступінь порушення")
        sev_group = QActionGroup(self)
        self.severity_actions = {}
        for name, value in SEVERITY_PRESETS:
            act = QAction(name, sev_group, checkable=True)
            act.triggered.connect(
                lambda _=False, v=value: self._set('severity', v))
            sev_menu.addAction(act)
            self.severity_actions[value] = act

        self.clahe_action = QAction("Локальний контраст (CLAHE)", self,
                                    checkable=True)
        self.clahe_action.setEnabled(gpu.CLAHE_KERNEL is not None)
        self.clahe_action.triggered.connect(
            lambda checked: self._set('clahe', checked))
        demo.addAction(self.clahe_action)

        self.modulate_action = QAction("Часова модуляція α", self,
                                       checkable=True)
        self.modulate_action.triggered.connect(
            lambda checked: self._set('modulate', checked))
        demo.addAction(self.modulate_action)

        demo.addSeparator()
        reset = QAction("Повернути звичайний режим", self)
        reset.triggered.connect(self.reset_demo)
        demo.addAction(reset)

    def _sync(self):
        """Reflect the current settings in the menu, icon and tooltip."""
        s = self.settings
        running = self.filter.running
        self.header.setText("Фільтр активний" if running
                            else "Фільтр вимкнено")
        self.toggle_action.setText(
            f"{'Вимкнути' if running else 'Увімкнути'} фільтр\t{HOTKEY_TEXT}")

        if s.cvd_type in self.type_actions:
            self.type_actions[s.cvd_type].setChecked(True)
        if s.auto_alpha:
            self.auto_action.setChecked(True)
        else:
            for name, value in ALPHA_PRESETS:
                self.gain_actions[name].setChecked(
                    abs(float(s.alpha) - value) < 0.05)
        if s.mode in self.mode_actions:
            self.mode_actions[s.mode].setChecked(True)
        for value, act in self.severity_actions.items():
            act.setChecked(abs(float(s.severity) - value) < 0.01)
        self.clahe_action.setChecked(bool(s.clahe))
        self.modulate_action.setChecked(bool(s.modulate))
        for i, act in enumerate(self.monitor_actions):
            act.setChecked(i == int(s.monitor_idx))

        self.tray.setIcon(make_icon(running))
        mode_note = "" if s.mode == "Дальтонізація" else f", {s.mode.lower()}"
        self.tray.setToolTip(
            f"{APP_NAME} — фільтр {'активний' if running else 'вимкнено'}\n"
            f"{color.UA_CVD[s.cvd_type]}, ступінь {float(s.severity):.2f}, "
            f"α {float(s.alpha):.2f}{mode_note}")

    def _on_activated(self, reason):
        if reason == QSystemTrayIcon.Trigger:
            self.menu.popup(QCursor.pos())
        elif reason == QSystemTrayIcon.DoubleClick:
            self.open_settings()

    # -- settings ------------------------------------------------------
    def _set(self, key, value):
        setattr(self.settings, key, value)
        self.settings.save()
        self.settings_window._load()
        self._sync()

    def _set_alpha(self, value):
        self.settings.auto_alpha = False
        self._set('alpha', float(value))

    def _set_monitor(self, idx):
        self.settings.monitor_idx = idx
        self.settings.save()
        # The camera is bound to one output when capture starts, so the
        # change only reaches the screen after a restart of the filter.
        if self.filter.running:
            self.filter.stop()
            QTimer.singleShot(800, self.filter.start)
        self.settings_window._load()
        self._sync()

    def refresh_monitors(self):
        # Reloading dxcam while it is duplicating an output would leave a
        # dangling interface, so the filter stops first.
        if self.filter.running:
            self.stop_filter()
        capture.reload_dxcam()
        self._fill_monitor_menu()
        self.settings_window.refresh_monitors()
        self._sync()

    def reset_demo(self):
        s = self.settings
        s.mode = "Дальтонізація"
        s.severity = 1.0
        s.clahe = False
        s.modulate = False
        s.save()
        self.settings_window._load()
        self._sync()

    def _toggle_autostart(self, checked):
        if not set_autostart(checked):
            self.autostart_action.setChecked(autostart_enabled())

    # -- filter --------------------------------------------------------
    def toggle_filter(self):
        self.stop_filter() if self.filter.running else self.start_filter()

    def start_filter(self):
        self.filter.start()
        self.settings.start_filter_on_launch = True
        self.settings.save()
        if self.settings_window.isVisible():
            # An open panel has to rise above the overlay that is about
            # to cover the screen.
            keep_above_filter(self.settings_window, self.filter)
        self._sync()
        self.tray.showMessage(
            APP_NAME,
            f"Фільтр увімкнено · {color.UA_CVD[self.settings.cvd_type]} · "
            f"{HOTKEY_TEXT} — вимкнути", make_icon(True), 2500)

    def stop_filter(self):
        self.filter.stop()
        self.settings.start_filter_on_launch = False
        self.settings.save()

    def _on_status(self, text):
        self.settings_window.set_status(text)

    def _on_filter_stopped(self):
        if self.settings_window.isVisible():
            # Filter is down: the panel goes back to an ordinary window.
            keep_above_filter(self.settings_window, self.filter)
        self._sync()

    def _on_alpha(self, value):
        self.settings_window._load()
        self._sync()

    # -- windows -------------------------------------------------------
    def open_settings(self):
        self.settings_window.show()
        self.settings_window.raise_()
        self.settings_window.activateWindow()

    def open_test(self):
        # The test measures chromatic thresholds, so the screen must show
        # unmodified colours while it runs.
        if self.filter.running:
            self.stop_filter()
        if self.test_dialog is None:
            self.test_dialog = TestDialog(self.settings)
            self.test_dialog.applied.connect(self._after_test)
        self.test_dialog.show()
        self.test_dialog.raise_()
        self.test_dialog.activateWindow()

    def _after_test(self):
        self.settings_window._load()
        self._sync()
        self.tray.showMessage(
            APP_NAME,
            f"Профіль оновлено: {color.UA_CVD[self.settings.cvd_type]}, "
            f"ступінь {float(self.settings.severity):.2f}",
            make_icon(True), 3000)

    def open_advanced(self):
        # A frozen build has no separate interpreter: the exe restarts
        # itself in the advanced mode instead.
        if getattr(sys, 'frozen', False):
            cmd, root = [sys.executable, "--full"], os.path.dirname(
                sys.executable)
        else:
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            cmd = [sys.executable, os.path.join(root, "run_full.py")]
        try:
            subprocess.Popen(cmd, cwd=root)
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

    TrayApp(app)             # kept alive by the event loop
    return app.exec()
