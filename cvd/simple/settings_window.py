"""Settings panel of the tray application; changes apply on the next frame."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QSlider, QVBoxLayout, QWidget)

from .. import capture, color, gpu
from .icons import make_icon
from .system import HOTKEY_TEXT, autostart_enabled, keep_above_filter, \
    release_from_filter, set_autostart

APP_NAME = "Колірна адаптація"


class SettingsWindow(QWidget):
    """Everyday parameters plus the demonstration modes in one panel."""

    changed = Signal()
    test_requested = Signal()

    def __init__(self, settings, screen_filter):
        super().__init__()
        self.settings = settings
        self.filter = screen_filter
        self._loading = False

        self.setWindowTitle(f"{APP_NAME} — налаштування")
        self.setWindowIcon(make_icon(True))
        self.setMinimumWidth(440)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)
        root.addWidget(self._vision_group())
        root.addWidget(self._correction_group())
        root.addWidget(self._demo_group())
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
        for t in color.CVD_TYPES:
            self.type_combo.addItem(color.UA_CVD[t], t)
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
        return box

    def _demo_group(self):
        """Modes used for demonstrations and measurements, not everyday use."""
        box = QGroupBox("Демонстрація і дослідження")
        form = QFormLayout(box)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(color.MODES)
        self.mode_combo.currentIndexChanged.connect(self._store)
        form.addRow("Режим показу:", self.mode_combo)

        hint = QLabel("Дальтонізація — корекція; Симуляція — як бачить "
                      "людина з CVD; Верифікація — як вона бачить "
                      "скориговане зображення.")
        hint.setWordWrap(True)
        hint.setEnabled(False)
        form.addRow("", hint)

        self.clahe = QCheckBox("Локальний контраст (CLAHE, потребує GPU)")
        self.clahe.setEnabled(gpu.CLAHE_KERNEL is not None)
        self.clahe.toggled.connect(self._store)
        form.addRow("", self.clahe)

        self.modulate = QCheckBox("Часова модуляція α (мерехтіння сплутаних "
                                  "кольорів)")
        self.modulate.toggled.connect(self._store)
        form.addRow("", self.modulate)

        self.mod_amp = QSlider(Qt.Horizontal)
        self.mod_amp.setRange(0, 150)          # 0.0 .. 1.5
        self.mod_amp.valueChanged.connect(self._store)
        self.mod_amp_label = QLabel("0.50")
        form.addRow("Амплітуда:", self._with_label(self.mod_amp,
                                                   self.mod_amp_label))

        self.mod_freq = QSlider(Qt.Horizontal)
        self.mod_freq.setRange(2, 30)          # 0.2 .. 3.0 Hz (WCAG 2.3.1)
        self.mod_freq.valueChanged.connect(self._store)
        self.mod_freq_label = QLabel("2.0 Гц")
        form.addRow("Частота:", self._with_label(self.mod_freq,
                                                 self.mod_freq_label))

        self.mod_wave = QComboBox()
        self.mod_wave.addItems(["Синус", "Трикутник", "Меандр"])
        self.mod_wave.currentIndexChanged.connect(self._store)
        form.addRow("Форма:", self.mod_wave)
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

        form.addRow("Гаряча клавіша:",
                    QLabel(f"{HOTKEY_TEXT} — увімкнути/вимкнути фільтр"))
        form.addRow("Обчислення:", QLabel(gpu.GPU_MESSAGE))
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
        capture.reload_dxcam()
        current = self.monitor_combo.currentIndex()
        self._loading = True
        self.monitor_combo.clear()
        self.monitor_combo.addItems(capture.monitor_labels())
        if 0 <= current < self.monitor_combo.count():
            self.monitor_combo.setCurrentIndex(current)
        self._loading = False

    def _load(self):
        self._loading = True
        s = self.settings
        self.type_combo.setCurrentIndex(
            max(0, self.type_combo.findData(s.cvd_type)))
        self.severity.setValue(int(round(float(s.severity) * 100)))
        self.alpha.setValue(int(round(float(s.alpha) * 100)))
        self.auto_alpha.setChecked(bool(s.auto_alpha))
        self.mode_combo.setCurrentText(s.mode)
        self.clahe.setChecked(bool(s.clahe) and gpu.CLAHE_KERNEL is not None)
        self.modulate.setChecked(bool(s.modulate))
        self.mod_amp.setValue(int(round(float(s.mod_amp) * 100)))
        self.mod_freq.setValue(int(round(float(s.mod_freq) * 10)))
        self.mod_wave.setCurrentText(s.mod_wave)
        self.monitor_combo.clear()
        self.monitor_combo.addItems(capture.monitor_labels())
        if 0 <= int(s.monitor_idx) < self.monitor_combo.count():
            self.monitor_combo.setCurrentIndex(int(s.monitor_idx))
        self.cursor.setChecked(bool(s.cursor))
        self.autostart.setChecked(autostart_enabled())
        self._loading = False
        self._update_labels()

    def _update_labels(self):
        self.severity_label.setText(f"{self.severity.value() / 100:.2f}")
        self.alpha_label.setText(f"{self.alpha.value() / 100:.2f}")
        self.mod_amp_label.setText(f"{self.mod_amp.value() / 100:.2f}")
        self.mod_freq_label.setText(f"{self.mod_freq.value() / 10:.1f} Гц")
        # Simulation shows the impairment itself, so correction controls
        # have no effect in that mode.
        simulating = self.mode_combo.currentText() == "Симуляція"
        self.alpha.setEnabled(not self.auto_alpha.isChecked()
                              and not simulating)
        self.auto_alpha.setEnabled(not simulating)
        self.modulate.setEnabled(not simulating)
        for w in (self.mod_amp, self.mod_freq, self.mod_wave):
            w.setEnabled(self.modulate.isChecked() and not simulating)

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
        s.mod_amp = self.mod_amp.value() / 100
        s.mod_freq = self.mod_freq.value() / 10
        s.mod_wave = self.mod_wave.currentText()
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

    def hideEvent(self, event):
        super().hideEvent(event)
        release_from_filter(self, self.filter)
