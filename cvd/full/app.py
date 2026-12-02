"""Розширений режим: вікно порівняння чотирьох панелей.

Дослідницький інтерфейс над ядром cvd: оригінал, симуляція сприйняття,
дальтонізація та верифікація показуються синхронно, з вибором методу
(попіксельний / матричний / гібридний) і пристрою обробки (CPU / GPU).

  Симуляція:     M
  Дальтонізація: D = I + alpha * S * (I - M)
  Верифікація:   M * D, послідовно, з обрізанням гами між кроками

Обчислення, матриці та фільтр екрана живуть у пакеті cvd і спільні з
простим (трейовим) застосунком.
"""

import ctypes
import os
import sys
import threading
import time
import tkinter as tk
import warnings
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont

from cvd import capture, color, gpu
from cvd.log import log
from cvd.screen_filter import ScreenFilter
from cvd.screening import CVDStaircase
from cvd.settings import Settings

warnings.filterwarnings('ignore')

# Aliases: the processing methods below read better with short names,
# and every one of them resolves to the shared engine.
cp = gpu.cp
CUPY_AVAILABLE = gpu.CUPY_AVAILABLE
CVD_KERNEL = gpu.CVD_KERNEL
CLAHE_KERNEL = gpu.CLAHE_KERNEL
clahe_luts = gpu.clahe_luts
cvd_kernel_apply = gpu.cvd_kernel_apply
clahe_kernel_apply = gpu.clahe_kernel_apply
_gpu_error = gpu.GPU_ERROR
_gpu_warmup_msg = gpu.GPU_MESSAGE

try:
    from numba import cuda
    NUMBA_AVAILABLE = cuda.is_available()
    log(f"numba cuda available: {NUMBA_AVAILABLE}")
except Exception:
    NUMBA_AVAILABLE = False
    log("numba not found")

# Delayed status callback - set after the UI is ready
_status_callback = None


def set_status(msg):
    if _status_callback:
        _status_callback(msg)

# ---------------------------------------------------------------------------
# Design system
# ---------------------------------------------------------------------------
# Direction: a laboratory instrument panel, not a consumer app. Two type
# roles - a UI face for controls, a monospace "instrument" face for every
# measured value (severity, alpha, timings, FPS), which are shown in
# inset readout fields.
#
# Constraint that drives the palette: a tool FOR people with colour vision
# deficiency must itself be usable by them. So nothing is encoded by hue
# alone - state is carried by luminance contrast, weight and position,
# and the single accent is a blue that stays distinguishable from the
# neutrals under protan, deutan and tritan simulation alike.

_UI_FACE = "Segoe UI" if sys.platform == 'win32' else "DejaVu Sans"
_MONO_FACE = "Consolas" if sys.platform == 'win32' else "DejaVu Sans Mono"

FONT_BASE    = (_UI_FACE, 10)
FONT_BOLD    = (_UI_FACE, 10, "bold")
FONT_LABEL   = (_UI_FACE, 10)
FONT_STATUS  = (_UI_FACE, 9)
FONT_TITLE   = (_UI_FACE, 15, "bold")
FONT_GROUP   = (_UI_FACE, 9, "bold")
FONT_READOUT = (_MONO_FACE, 11, "bold")
FONT_MONO    = (_MONO_FACE, 9)

THEMES = {
    'day': {
        'name':      "Денна",
        'bg':        '#E4E7EC',   # instrument case
        'surface':   '#F7F8FA',   # panel face
        'inset':     '#DCE1E8',   # recessed readout field
        'border':    '#B9C0CA',
        'text':      '#161A1F',
        'muted':     '#5A6472',
        'accent':    '#0B6E99',   # single accent, CVD-distinguishable
        'accent_fg': '#FFFFFF',
        'hover':     '#E8EBEF',
        'canvas':    '#9AA1AA',   # neutral image backdrop
        'readout':   '#0B4F6C',
    },
    'night': {
        'name':      "Нічна",
        'bg':        '#13161B',
        'surface':   '#1C2027',
        'inset':     '#0E1116',
        'border':    '#333B46',
        'text':      '#E7EBF0',
        'muted':     '#8C97A5',
        'accent':    '#4FA6D4',
        'accent_fg': '#0B1116',
        'hover':     '#262C35',
        'canvas':    '#2A2F37',
        'readout':   '#6FC3EC',
    },
}

# Panel titles (also used for the exported comparison figure)
PANEL_TITLES = {
    'original':     "Оригінальне зображення",
    'simulation':   "Симуляція CVD (модель Мачадо)",
    'daltonization': "Дальтонізація (скориговане зображення)",
    'verification': "Верифікація (сприйняття скоригованого)",
}

UA_CVD = color.UA_CVD

# One-line explanation of what each panel is and who it is for.
PANEL_HINTS = {
    'original':      "вхідні дані",
    'simulation':    "M · x  —  як бачить користувач з CVD зараз",
    'daltonization': "D · x  —  що показує система замість оригіналу",
    'verification':  "M · (D · x)  —  як користувач бачить скориговане",
}


class _PanelSettings:
    """Live view of the filter panel's Tk variables for the engine.

    The engine re-reads its parameters every frame, so exposing the Tk
    variables as attributes is enough to drive the shared pipeline from
    this window - no second copy of it, and no apply step.
    """

    def __init__(self, app):
        self._app = app

    @property
    def mode(self):
        return self._app.rt_mode_var.get()

    @property
    def cvd_type(self):
        return self._app.cvd_type_var.get()

    @property
    def severity(self):
        return self._app.severity_var.get()

    @property
    def alpha(self):
        return self._app.alpha_var.get()

    @alpha.setter
    def alpha(self, value):
        # Auto-alpha runs in the filter thread, and Tk variables may only
        # be touched from the thread that owns the interpreter.
        self._app.root.after(0, self._app.alpha_var.set, value)

    @property
    def clahe(self):
        return self._app.rt_clahe_var.get()

    @property
    def auto_alpha(self):
        return self._app.rt_autoalpha_var.get()

    @property
    def modulate(self):
        return self._app.rt_modulate_var.get()

    @property
    def mod_amp(self):
        return self._app.rt_mod_amp_var.get()

    @property
    def mod_freq(self):
        return self._app.rt_mod_freq_var.get()

    @property
    def mod_wave(self):
        return self._app.rt_mod_wave_var.get()

    @property
    def cursor(self):
        return self._app.rt_cursor_var.get()

    @property
    def monitor_idx(self):
        return max(0, self._app.rt_monitor_combo.current())


class CVDComparisonApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Дослідження методів адаптації зображень для людей з CVD "
                        "— симуляція та дальтонізація")

        # Fit the window to the actual screen instead of a fixed size:
        # on 1366x768 laptops or at 125-150% Windows DPI scaling a fixed
        # 1500x950 window pushed the controls off-screen.
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        w = min(1500, int(sw * 0.9))
        h = min(950, int(sh * 0.88))
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 20)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

        self.original_image = None
        # Processing results keyed like PANEL_TITLES
        self.results = {}

        self._prefs = Settings()
        self.theme_name = self._load_pref('theme', 'day')
        if self.theme_name not in THEMES:
            self.theme_name = 'day'
        self.theme = THEMES[self.theme_name]
        self.themed_canvases = []
        self.themed_toplevels = []

        # Persistent GPU cache
        self.img_gpu_cached  = None
        self.matrix_gpu_cache = {}

        self.setup_ui()

        # Hook up global status callback
        global _status_callback
        _status_callback = self._set_status

        if _gpu_warmup_msg:
            self._set_status(_gpu_warmup_msg)

        log("ui ready")

    # ------------------------------------------------------------------
    def _set_status(self, msg: str):
        """Thread-safe status bar update."""
        self.root.after(0, lambda: self.status_var.set(msg))

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Theming
    # ------------------------------------------------------------------
    def _load_pref(self, key, default=None):
        """Read from the profile shared with the tray application."""
        return getattr(self._prefs, key, default)

    def _save_pref(self, key, value):
        setattr(self._prefs, key, value)
        self._prefs.save()

    def _apply_theme(self):
        """Configure every ttk style from the active token set.

        'clam' is used as the base engine because it is the only bundled
        ttk theme that honours background/border colours on all widgets.
        """
        t = self.theme
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass

        self.root.configure(background=t['bg'])

        style.configure('.', background=t['bg'], foreground=t['text'],
                        fieldbackground=t['surface'], bordercolor=t['border'],
                        lightcolor=t['surface'], darkcolor=t['surface'],
                        focuscolor=t['accent'], font=FONT_BASE)

        style.configure('TFrame', background=t['bg'])
        style.configure('Surface.TFrame', background=t['surface'])
        style.configure('TLabel', background=t['bg'], foreground=t['text'],
                        font=FONT_LABEL)
        style.configure('Muted.TLabel', background=t['bg'],
                        foreground=t['muted'], font=FONT_STATUS)
        style.configure('Title.TLabel', background=t['bg'],
                        foreground=t['text'], font=FONT_TITLE)
        style.configure('Sub.TLabel', background=t['bg'],
                        foreground=t['muted'], font=FONT_STATUS)
        style.configure('Group.TLabel', background=t['surface'],
                        foreground=t['text'], font=FONT_LABEL)

        # Instrument readouts: monospace value on a recessed field.
        style.configure('Readout.TLabel', background=t['inset'],
                        foreground=t['readout'], font=FONT_READOUT,
                        padding=(8, 3), anchor=tk.CENTER,
                        borderwidth=1, relief='solid')

        style.configure('TLabelframe', background=t['surface'],
                        bordercolor=t['border'], borderwidth=1,
                        relief='solid')
        style.configure('TLabelframe.Label', background=t['surface'],
                        foreground=t['accent'], font=FONT_GROUP)
        style.configure('Panel.TLabelframe', background=t['bg'],
                        bordercolor=t['border'])
        style.configure('Panel.TLabelframe.Label', background=t['bg'],
                        foreground=t['muted'], font=FONT_GROUP)

        style.configure('TButton', background=t['surface'],
                        foreground=t['text'], bordercolor=t['border'],
                        borderwidth=1, relief='solid', padding=(10, 6),
                        font=FONT_BASE)
        style.map('TButton',
                  background=[('pressed', t['inset']), ('active', t['hover'])],
                  bordercolor=[('active', t['accent'])])

        style.configure('Accent.TButton', background=t['accent'],
                        foreground=t['accent_fg'], bordercolor=t['accent'],
                        font=FONT_BOLD, padding=(10, 7))
        style.map('Accent.TButton',
                  background=[('pressed', t['readout']),
                              ('active', t['accent'])],
                  foreground=[('active', t['accent_fg'])])

        style.configure('Icon.TButton', padding=(8, 4), font=FONT_BASE)

        style.configure('TCombobox', fieldbackground=t['surface'],
                        background=t['surface'], foreground=t['text'],
                        arrowcolor=t['accent'], bordercolor=t['border'],
                        selectbackground=t['surface'],
                        selectforeground=t['text'], padding=(6, 4))
        style.map('TCombobox',
                  fieldbackground=[('readonly', t['surface'])],
                  bordercolor=[('focus', t['accent'])])
        # The dropdown list is a classic tk widget, styled via options
        self.root.option_add('*TCombobox*Listbox.background', t['surface'])
        self.root.option_add('*TCombobox*Listbox.foreground', t['text'])
        self.root.option_add('*TCombobox*Listbox.selectBackground',
                             t['accent'])
        self.root.option_add('*TCombobox*Listbox.selectForeground',
                             t['accent_fg'])
        self.root.option_add('*TCombobox*Listbox.font', FONT_BASE)

        style.configure('Horizontal.TScale', background=t['surface'],
                        troughcolor=t['inset'], bordercolor=t['border'],
                        lightcolor=t['accent'], darkcolor=t['accent'])
        style.configure('TCheckbutton', background=t['surface'],
                        foreground=t['text'], focuscolor=t['accent'],
                        indicatorcolor=t['surface'], font=FONT_BASE)
        style.map('TCheckbutton',
                  indicatorcolor=[('selected', t['accent'])],
                  background=[('active', t['surface'])])
        style.configure('TSeparator', background=t['border'])
        style.configure('TCanvas', background=t['canvas'])

        # Live widgets that ttk styles do not reach
        for cv in getattr(self, 'themed_canvases', []):
            try:
                cv.configure(background=t['canvas'])
            except tk.TclError:
                pass
        for top in list(getattr(self, 'themed_toplevels', [])):
            try:
                top.configure(background=t['bg'])
            except tk.TclError:
                self.themed_toplevels.remove(top)

    def toggle_theme(self):
        self.theme_name = 'night' if self.theme_name == 'day' else 'day'
        self.theme = THEMES[self.theme_name]
        self._apply_theme()
        self.theme_btn.config(
            text="☀  Денна" if self.theme_name == 'night' else "☾  Нічна")
        self._save_pref('theme', self.theme_name)
        # Redraw images so they sit on the new backdrop
        for key, canvas in self.canvases.items():
            if key in self.results:
                self.display_image(self.results[key], canvas)

    # ------------------------------------------------------------------
    def setup_ui(self):
        """Build the interface."""

        self._apply_theme()

        main_frame = ttk.Frame(self.root, padding=(14, 10, 14, 10))
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=1)

        # === Header: identity left, theme switch right ===
        header = ttk.Frame(main_frame)
        header.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        header.columnconfigure(0, weight=1)

        titles = ttk.Frame(header)
        titles.grid(row=0, column=0, sticky=tk.W)
        ttk.Label(titles, text="Адаптація зображень для людей з CVD",
                  style='Title.TLabel').pack(anchor=tk.W)
        ttk.Label(titles,
                  text="Симуляція за моделлю Мачадо · дальтонізація · "
                       "перевірка сприйняття",
                  style='Sub.TLabel').pack(anchor=tk.W, pady=(2, 0))

        self.theme_btn = ttk.Button(
            header, style='Icon.TButton',
            text="☀  Денна" if self.theme_name == 'night' else "☾  Нічна",
            command=self.toggle_theme)
        self.theme_btn.grid(row=0, column=1, sticky=tk.E)

        # === Control panel: three compact groups laid out side by side.
        # Grouping keeps every control reachable at 125-150% Windows DPI
        # scaling, where a single wide row used to overflow the screen.
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        for c in range(3):
            control_frame.columnconfigure(c, weight=1, uniform="ctl")

        # --- Group 1: source and processing engine
        g1 = ttk.LabelFrame(control_frame, text="ДЖЕРЕЛО ТА МЕТОД",
                            padding=(10, 8))
        g1.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 6))
        g1.columnconfigure(1, weight=1)

        ttk.Button(g1, text="Завантажити зображення", command=self.load_image
                   ).grid(row=0, column=0, columnspan=2,
                          sticky=tk.EW, padx=3, pady=(0, 8))

        ttk.Label(g1, text="Пристрій", style='Group.TLabel'
                  ).grid(row=1, column=0, sticky=tk.E, padx=(3, 8), pady=4)
        self.device_var = tk.StringVar(value="CPU")
        ttk.Combobox(g1, textvariable=self.device_var, values=["CPU", "GPU"],
                     state="readonly", width=10, font=FONT_BASE
                     ).grid(row=1, column=1, sticky=tk.EW, padx=3, pady=4)

        ttk.Label(g1, text="Метод", style='Group.TLabel'
                  ).grid(row=2, column=0, sticky=tk.E, padx=(3, 8), pady=4)
        self.method_var = tk.StringVar(value="Матричний")
        methods = ["Попіксельний", "Матричний", "Гібридний (Machado + CLAHE)"]
        ttk.Combobox(g1, textvariable=self.method_var, values=methods,
                     state="readonly", width=24, font=FONT_BASE
                     ).grid(row=2, column=1, sticky=tk.EW, padx=3, pady=4)

        # --- Group 2: CVD parameters
        g2 = ttk.LabelFrame(control_frame, text="ПАРАМЕТРИ ЗОРУ",
                            padding=(10, 8))
        g2.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=6)
        g2.columnconfigure(1, weight=1)

        ttk.Label(g2, text="Тип", style='Group.TLabel'
                  ).grid(row=0, column=0, sticky=tk.E, padx=(3, 8), pady=4)
        self.cvd_type_var = tk.StringVar(value="protan")
        ttk.Combobox(g2, textvariable=self.cvd_type_var,
                     values=["protan", "deutan", "tritan"],
                     state="readonly", width=10, font=FONT_BASE
                     ).grid(row=0, column=1, columnspan=2,
                            sticky=tk.EW, padx=3, pady=4)

        ttk.Label(g2, text="Ступінь", style='Group.TLabel'
                  ).grid(row=1, column=0, sticky=tk.E, padx=(3, 8), pady=4)
        self.severity_var = tk.DoubleVar(value=1.0)
        ttk.Scale(g2, from_=0.0, to=1.0, variable=self.severity_var,
                  orient=tk.HORIZONTAL
                  ).grid(row=1, column=1, sticky=tk.EW, padx=3, pady=4)
        self.severity_label = ttk.Label(g2, text="1.00", style='Readout.TLabel')
        self.severity_label.grid(row=1, column=2, padx=(6, 3))
        self.severity_var.trace('w', self.update_severity_label)

        ttk.Label(g2, text="Корекція α", style='Group.TLabel'
                  ).grid(row=2, column=0, sticky=tk.E, padx=(3, 8), pady=4)
        self.alpha_var = tk.DoubleVar(value=1.0)
        ttk.Scale(g2, from_=0.0, to=2.5, variable=self.alpha_var,
                  orient=tk.HORIZONTAL
                  ).grid(row=2, column=1, sticky=tk.EW, padx=3, pady=4)
        self.alpha_label = ttk.Label(g2, text="1.00", style='Readout.TLabel')
        self.alpha_label.grid(row=2, column=2, padx=(6, 3))
        self.alpha_var.trace('w', self.update_alpha_label)

        ttk.Button(g2, text="Підібрати α за зображенням",
                   command=self.auto_alpha
                   ).grid(row=3, column=0, columnspan=3,
                          sticky=tk.EW, padx=3, pady=(8, 0))

        # --- Group 3: actions
        g3 = ttk.LabelFrame(control_frame, text="ДІЇ", padding=(10, 8))
        g3.grid(row=0, column=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(6, 0))
        g3.columnconfigure(0, weight=1)
        g3.columnconfigure(1, weight=1)

        ttk.Button(g3, text="Обробити", style='Accent.TButton',
                   command=self.process_image
                   ).grid(row=0, column=0, columnspan=2,
                          sticky=tk.EW, padx=3, pady=(0, 8))
        ttk.Button(g3, text="Зберегти результат", command=self.save_corrected
                   ).grid(row=1, column=0, sticky=tk.EW, padx=3, pady=3)
        ttk.Button(g3, text="Зберегти 2×2", command=self.save_comparison
                   ).grid(row=1, column=1, sticky=tk.EW, padx=3, pady=3)
        ttk.Button(g3, text="Тест зору", command=self.open_cvd_test
                   ).grid(row=2, column=0, sticky=tk.EW, padx=3, pady=3)
        ttk.Button(g3, text="Фільтр екрана", command=self.open_filter_panel
                   ).grid(row=2, column=1, sticky=tk.EW, padx=3, pady=3)

        self.time_label = ttk.Label(g3, text="—", style='Readout.TLabel')
        self.time_label.grid(row=3, column=0, columnspan=2,
                             sticky=tk.EW, padx=3, pady=(8, 0))

        # === 2x2 image grid ===
        images_frame = ttk.Frame(main_frame)
        images_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        for c in (0, 1):
            images_frame.columnconfigure(c, weight=1)
        for r in (0, 1):
            images_frame.rowconfigure(r, weight=1)

        self.canvases = {}
        layout = [
            ('original',      0, 0), ('simulation',   0, 1),
            ('daltonization', 1, 0), ('verification', 1, 1),
        ]
        for key, r, c in layout:
            frame = ttk.LabelFrame(images_frame, text=PANEL_TITLES[key].upper(),
                                   style='Panel.TLabelframe', padding=4)
            frame.grid(row=r, column=c, sticky=(tk.W, tk.E, tk.N, tk.S),
                       padx=4, pady=4)
            frame.rowconfigure(1, weight=1)
            frame.columnconfigure(0, weight=1)
            ttk.Label(frame, text=PANEL_HINTS[key], style='Sub.TLabel'
                      ).grid(row=0, column=0, sticky=tk.W, padx=2,
                             pady=(0, 3))
            # Small intrinsic size: the canvases grow via grid weights,
            # but must be able to SHRINK so the window fits on 1366x768
            # laptops (tk's default canvas size would force ~530px of
            # height for the two rows alone).
            canvas = tk.Canvas(frame, bg=self.theme['canvas'],
                               width=240, height=160, highlightthickness=0)
            canvas.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
            self.canvases[key] = canvas
            self.themed_canvases.append(canvas)

        # === Status bar: message left, hardware right ===
        status_frame = ttk.Frame(main_frame, padding=(2, 8, 2, 0))
        status_frame.grid(row=3, column=0, sticky=(tk.W, tk.E))
        status_frame.columnconfigure(0, weight=1)

        self.status_var = tk.StringVar(value="Готово.")
        ttk.Label(status_frame, textvariable=self.status_var,
                  style='Muted.TLabel', anchor=tk.W
                  ).grid(row=0, column=0, sticky=tk.W)

        gpu_status = "CuPy ✓" if CUPY_AVAILABLE else "CuPy ✗"
        numba_status = "Numba CUDA ✓" if NUMBA_AVAILABLE else "Numba CUDA ✗"
        hw_label = ttk.Label(status_frame,
                             text=f"{gpu_status}   ·   {numba_status}",
                             style='Muted.TLabel', anchor=tk.E)
        hw_label.grid(row=0, column=1, sticky=tk.E)
        if _gpu_error:
            # Make the real reason reachable instead of leaving the user
            # with a bare cross next to "CuPy".
            hw_label.configure(cursor="question_arrow")
            hw_label.bind("<Button-1>", lambda e: messagebox.showinfo(
                "Чому GPU недоступний",
                f"{_gpu_error}\n\n"
                "Застосунок працює на CPU — усі функції доступні, "
                "але повільніше.\n\n"
                "Найчастіші причини:\n"
                "• теку .venv скопійовано з іншого комп'ютера;\n"
                "• встановлено CuPy не під ту версію CUDA;\n"
                "• драйвер NVIDIA застарілий або GPU відсутній.\n\n"
                "Діагностика:  python check_env.py"))

        # Minimum size = what the controls actually need, so the user
        # cannot shrink the window until buttons are clipped. Capped by
        # the screen so the window always stays reachable.
        self.root.update_idletasks()
        need_w = min(self.root.winfo_reqwidth(),
                     int(self.root.winfo_screenwidth() * 0.95))
        need_h = min(self.root.winfo_reqheight(),
                     int(self.root.winfo_screenheight() * 0.92))
        self.root.minsize(need_w, need_h)

    # ------------------------------------------------------------------
    def update_severity_label(self, *args):
        self.severity_label.config(text=f"{self.severity_var.get():.2f}")

    def update_alpha_label(self, *args):
        self.alpha_label.config(text=f"{self.alpha_var.get():.2f}")

    # ------------------------------------------------------------------
    def load_image(self):
        """Load image with Unicode path support."""
        file_path = filedialog.askopenfilename(
            title="Виберіть зображення",
            filetypes=[("Зображення", "*.jpg *.jpeg *.png *.bmp"), ("Всі файли", "*.*")]
        )

        if file_path:
            try:
                fname = os.path.basename(file_path)
                log(f"loading image: {fname}")
                self._set_status("Завантаження зображення...")
                with open(file_path, 'rb') as f:
                    file_bytes = np.frombuffer(f.read(), np.uint8)
                    self.original_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                if self.original_image is None:
                    log(f"failed to decode: {fname}")
                    messagebox.showerror("Помилка", "Не вдалося завантажити зображення.")
                    self._set_status("Помилка: не вдалося завантажити зображення.")
                    return

                h, w = self.original_image.shape[:2]
                size_kb = os.path.getsize(file_path) // 1024
                log(f"loaded: {fname}  {w}x{h}  {size_kb} kb")

                # Upload new image to GPU cache
                if CUPY_AVAILABLE:
                    log("uploading to gpu memory...")
                    self._set_status("Завантаження зображення у відеопам'ять...")
                    self.img_gpu_cached = cp.asarray(self.original_image, dtype=cp.float32) / 255.0
                    cp.cuda.Stream.null.synchronize()
                    log("gpu upload done")
                    self._set_status("Зображення завантажено — відеопам'ять готова.")
                else:
                    self._set_status(f"Зображення завантажено: {w}x{h} px.")

                self.results = {'original': self.original_image}
                self.display_image(self.original_image, self.canvases['original'])
                for key in ('simulation', 'daltonization', 'verification'):
                    self.canvases[key].delete("all")
                self.time_label.config(text="—")

            except Exception as e:
                log(f"load error: {e}")
                messagebox.showerror("Помилка", f"Не вдалося відкрити файл:\n{e}")
                self._set_status(f"Помилка: {e}")

    # ------------------------------------------------------------------
    def display_image(self, cv_image, canvas):
        """Render a cv2 image on a Tkinter canvas."""
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

        canvas.update()
        canvas_width  = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        img_height, img_width = rgb_image.shape[:2]
        scale_w = canvas_width  / img_width
        scale_h = canvas_height / img_height
        scale   = min(scale_w, scale_h, 1.0)

        new_width  = max(1, int(img_width  * scale))
        new_height = max(1, int(img_height * scale))
        resized = cv2.resize(rgb_image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        pil_image = Image.fromarray(resized)
        photo = ImageTk.PhotoImage(pil_image)

        canvas.delete("all")
        canvas.create_image(canvas_width // 2, canvas_height // 2,
                            image=photo, anchor=tk.CENTER)
        canvas.image = photo

    # ------------------------------------------------------------------
    def process_image(self):
        """Start image processing in a background thread."""
        if self.original_image is None:
            messagebox.showwarning("Увага", "Спочатку завантажте зображення.")
            return

        thread = threading.Thread(target=self._process_image_thread)
        thread.start()

    def _process_image_thread(self):
        """Compute simulation, daltonization and verification views.

        Semantics of the three panels:
          - Simulation is a *perception model*: always the pure Machado
            matrix M, no contrast post-processing.
          - Daltonization is the *correction pipeline*: matrix D, and if
            the hybrid method is selected, CLAHE is applied here (and
            only here) — CLAHE is part of the correction, not of the
            perception model.
          - Verification applies the perception model M to the corrected
            image: what the CVD user actually sees after correction.
        """
        device   = self.device_var.get()
        method   = self.method_var.get()
        cvd_type = self.cvd_type_var.get()
        severity = self.severity_var.get()
        alpha    = self.alpha_var.get()

        if device == "GPU":
            if method == "Попіксельний" and not (NUMBA_AVAILABLE
                                                 or CVD_KERNEL is not None):
                self.root.after(0, lambda: messagebox.showerror(
                    "Помилка",
                    "Попіксельний метод на GPU недоступний: немає ані "
                    "Numba CUDA, ані CUDA-ядра CuPy."))
                self._set_status("Помилка: попіксельний GPU недоступний.")
                return
            elif not CUPY_AVAILABLE:
                self.root.after(0, lambda: messagebox.showerror(
                    "Помилка", "CuPy недоступна."))
                self._set_status("Помилка: CuPy недоступна.")
                return

        log(f"process start  device={device}  method={method}  "
            f"type={cvd_type}  severity={severity:.2f}")
        self._set_status(f"Обробка — {device} / {method} / {UA_CVD[cvd_type]} / "
                         f"ступінь {severity:.2f} ...")

        try:
            m_sim  = self.get_cvd_matrix(cvd_type, severity)                   # M
            m_dalt = self.get_daltonization_matrix(cvd_type, severity, alpha)  # D(α)

            t0 = time.perf_counter()
            simulation = self.run_pipeline(m_sim, device, method,
                                           cache_key=f"sim_{cvd_type}_{severity}",
                                           apply_clahe=False)
            t_sim = time.perf_counter() - t0

            t0 = time.perf_counter()
            daltonized = self.run_pipeline(m_dalt, device, method,
                                           cache_key=f"dalt_{cvd_type}_{severity}_{alpha}",
                                           apply_clahe=True)
            t_dalt = time.perf_counter() - t0

            # Verification: perception model applied to the corrected
            # image. Pure visualisation step — always plain matrix on CPU.
            t0 = time.perf_counter()
            verification = self.process_matrix_cpu(daltonized, m_sim)
            t_ver = time.perf_counter() - t0

            log(f"process done  sim={t_sim:.4f}s  dalt={t_dalt:.4f}s  ver={t_ver:.4f}s")

            self.results.update({
                'original':      self.original_image,
                'simulation':    simulation,
                'daltonization': daltonized,
                'verification':  verification,
            })

            self.root.after(0, lambda: self.display_image(simulation,   self.canvases['simulation']))
            self.root.after(0, lambda: self.display_image(daltonized,   self.canvases['daltonization']))
            self.root.after(0, lambda: self.display_image(verification, self.canvases['verification']))
            self.root.after(0, lambda: self.time_label.config(
                text=f"сим {t_sim*1000:.0f} мс   ·   дальт {t_dalt*1000:.0f} мс"))
            self._set_status(
                f"Готово — {device} / {method} / {UA_CVD[cvd_type]} / "
                f"ступінь {severity:.2f} — дальтонізація {t_dalt:.4f} с")

        except Exception as e:
            import traceback
            traceback.print_exc()
            log(f"process error: {e}")
            self.root.after(0, lambda: messagebox.showerror(
                "Помилка", f"Помилка обробки:\n{str(e)}"))
            self._set_status(f"Помилка обробки: {e}")

    # ------------------------------------------------------------------
    def run_pipeline(self, matrix, device, method, cache_key, apply_clahe):
        """Run the selected processing pipeline with the given 3x3 matrix.

        apply_clahe is honoured only for the hybrid method: CLAHE belongs
        to the correction pipeline, so simulation views pass False.
        """
        hybrid = method.startswith("Гібридний")
        use_clahe = hybrid and apply_clahe

        if device == "CPU":
            if method == "Попіксельний":
                result = self.process_pixel_cpu(self.original_image, matrix)
            else:
                result = self.process_matrix_cpu(self.original_image, matrix)
        else:  # GPU
            if method == "Попіксельний":
                result = self.process_pixel_gpu(self.original_image, matrix)
            else:
                result = self.process_matrix_gpu_cached(matrix, cache_key)

        if use_clahe:
            result = self.apply_clahe(result)
        return result

    @staticmethod
    def apply_clahe(image):
        """Adaptive histogram equalisation on the L channel (LAB space)."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b   = cv2.split(lab)
        clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe   = clahe.apply(l)
        lab_clahe = cv2.merge([l_clahe, a, b])
        return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    # ------------------------------------------------------------------
    def save_corrected(self):
        """Save the daltonized (corrected) image."""
        if 'daltonization' not in self.results:
            messagebox.showwarning("Увага", "Немає скоригованого зображення для збереження.")
            return
        self._save_cv_image(self.results['daltonization'], "Зберегти скориговане зображення")

    def _save_cv_image(self, image, title):
        file_path = filedialog.asksaveasfilename(
            title=title,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")]
        )
        if not file_path:
            return
        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == '.png':
                encode_param = [int(cv2.IMWRITE_PNG_COMPRESSION), 9]
            else:
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            success, buffer = cv2.imencode(ext, image, encode_param)
            if success:
                with open(file_path, 'wb') as f:
                    f.write(buffer)
                log(f"saved: {file_path}  {len(buffer)//1024} kb")
                messagebox.showinfo("Успіх", f"Зображення збережено:\n{file_path}")
                self._set_status(f"Збережено: {file_path}")
            else:
                messagebox.showerror("Помилка", "Не вдалося закодувати зображення.")
        except Exception as e:
            log(f"save error: {e}")
            messagebox.showerror("Помилка", f"Не вдалося зберегти файл:\n{e}")

    def save_comparison(self):
        """Save a labelled 2x2 comparison figure (ready for the thesis)."""
        required = ('original', 'simulation', 'daltonization', 'verification')
        if not all(k in self.results for k in required):
            messagebox.showwarning("Увага", "Спочатку виконайте обробку зображення.")
            return

        file_path = filedialog.asksaveasfilename(
            title="Зберегти порівняння",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
        )
        if not file_path:
            return

        try:
            cvd_type = self.cvd_type_var.get()
            severity = self.severity_var.get()

            # Downscale panels for a compact figure
            max_w = 720
            panels = []
            for key in required:
                bgr = self.results[key]
                h, w = bgr.shape[:2]
                if w > max_w:
                    scale = max_w / w
                    bgr = cv2.resize(bgr, (max_w, int(h * scale)),
                                     interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                panels.append((PANEL_TITLES[key], Image.fromarray(rgb)))

            pw, ph = panels[0][1].size
            pad, lab_h, head_h = 12, 34, 40
            canvas = Image.new('RGB',
                               (2 * pw + 3 * pad, head_h + 2 * (ph + lab_h) + 3 * pad),
                               (255, 255, 255))
            draw = ImageDraw.Draw(canvas)
            try:
                font  = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
                fonth = ImageFont.truetype("DejaVuSans.ttf", 18)
            except OSError:
                try:
                    font  = ImageFont.truetype(
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
                    fonth = ImageFont.truetype(
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
                except OSError:
                    font = fonth = ImageFont.load_default()

            header = (f"Тип CVD: {UA_CVD[cvd_type]}   |   Ступінь: {severity:.2f}   |   "
                      f"α: {self.alpha_var.get():.2f}   |   "
                      f"Метод: {self.method_var.get()} ({self.device_var.get()})")
            draw.text((pad, pad), header, fill=(0, 0, 0), font=fonth)

            for i, (title, img) in enumerate(panels):
                x = pad + (i % 2) * (pw + pad)
                y = head_h + pad + (i // 2) * (ph + lab_h + pad)
                draw.text((x, y + 6), title, fill=(0, 0, 0), font=font)
                canvas.paste(img, (x, y + lab_h))

            canvas.save(file_path)
            log(f"comparison saved: {file_path}")
            messagebox.showinfo("Успіх", f"Порівняння збережено:\n{file_path}")
            self._set_status(f"Порівняння збережено: {file_path}")

        except Exception as e:
            import traceback
            traceback.print_exc()
            log(f"comparison save error: {e}")
            messagebox.showerror("Помилка", f"Не вдалося зберегти порівняння:\n{e}")

    # ------------------------------------------------------------------
    # Real-time screen filter (pipeline lives in cvd.screen_filter)
    # ------------------------------------------------------------------

    def open_filter_panel(self):
        """Small always-on-top control panel for the screen filter."""
        if sys.platform != 'win32':
            messagebox.showerror("Помилка",
                                 "Фільтр екрана працює лише у Windows.")
            return
        if getattr(self, 'filter_panel', None) and \
                self.filter_panel.winfo_exists():
            self.filter_panel.lift()
            return

        panel = tk.Toplevel(self.root)
        panel.configure(background=self.theme['bg'])
        self.themed_toplevels.append(panel)
        self.filter_panel = panel
        panel.title("Фільтр екрана")
        panel.attributes('-topmost', True)
        panel.resizable(False, False)
        # Anchor to the top-right of the screen: the panel is tall, and
        # centring it on small displays pushed Start below the taskbar.
        panel.update_idletasks()
        panel.geometry(f"+{max(0, panel.winfo_screenwidth() - 340)}+30")
        frame = ttk.Frame(panel, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Режим:").grid(row=0, column=0, sticky=tk.E, padx=4, pady=3)
        self.rt_mode_var = tk.StringVar(value="Дальтонізація")
        ttk.Combobox(frame, textvariable=self.rt_mode_var,
                     values=["Симуляція", "Дальтонізація", "Верифікація"],
                     state="readonly", width=16, font=FONT_BASE
                     ).grid(row=0, column=1, padx=4, pady=3)

        ttk.Label(frame, text="Тип CVD:").grid(row=1, column=0, sticky=tk.E, padx=4, pady=3)
        ttk.Combobox(frame, textvariable=self.cvd_type_var,
                     values=["protan", "deutan", "tritan"],
                     state="readonly", width=16, font=FONT_BASE
                     ).grid(row=1, column=1, padx=4, pady=3)

        ttk.Label(frame, text="Ступінь:").grid(row=2, column=0, sticky=tk.E, padx=4, pady=3)
        ttk.Scale(frame, from_=0.0, to=1.0, variable=self.severity_var,
                  orient=tk.HORIZONTAL, length=150
                  ).grid(row=2, column=1, padx=4, pady=3)

        ttk.Label(frame, text="α:").grid(row=3, column=0, sticky=tk.E, padx=4, pady=3)
        ttk.Scale(frame, from_=0.0, to=2.5, variable=self.alpha_var,
                  orient=tk.HORIZONTAL, length=150
                  ).grid(row=3, column=1, padx=4, pady=3)

        ttk.Label(frame, text="Монітор:").grid(row=4, column=0, sticky=tk.E, padx=4, pady=3)
        mon_frame = ttk.Frame(frame)
        mon_frame.grid(row=4, column=1, padx=4, pady=3, sticky=tk.W)
        self.rt_monitor_var = tk.StringVar()
        self.rt_monitor_combo = ttk.Combobox(mon_frame,
                                             textvariable=self.rt_monitor_var,
                                             state="readonly", width=18,
                                             font=FONT_BASE)
        self.rt_monitor_combo.pack(side=tk.LEFT)
        ttk.Button(mon_frame, text="⟳", width=3,
                   command=lambda: self._refresh_monitors(reload_dxcam=True)
                   ).pack(side=tk.LEFT, padx=(4, 0))
        self._refresh_monitors()

        # Off by default: the overlay is click-through, so the real
        # system cursor is drawn on top of it anyway. This option only
        # helps in the rare setups where it is not.
        self.rt_cursor_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame, text="Малювати курсор (якщо системного не видно)",
                        variable=self.rt_cursor_var
                        ).grid(row=5, column=0, columnspan=2, pady=3)

        ttk.Separator(frame, orient=tk.HORIZONTAL).grid(
            row=6, column=0, columnspan=2, sticky=tk.EW, pady=6)

        self.rt_autoalpha_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame,
                        text="Авто-α за вмістом екрана (раз на секунду)",
                        variable=self.rt_autoalpha_var
                        ).grid(row=7, column=0, columnspan=2, pady=(8, 2))

        self.rt_clahe_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame,
                        text="Локальний контраст (CLAHE)",
                        variable=self.rt_clahe_var
                        ).grid(row=8, column=0, columnspan=2, pady=2)

        self.rt_modulate_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame,
                        text="Динамічна модуляція α (виділення контурів)",
                        variable=self.rt_modulate_var
                        ).grid(row=9, column=0, columnspan=2, pady=2)

        ttk.Label(frame, text="Амплітуда:").grid(row=10, column=0,
                                                 sticky=tk.E, padx=4)
        self.rt_mod_amp_var = tk.DoubleVar(value=0.5)
        ttk.Scale(frame, from_=0.0, to=1.5, variable=self.rt_mod_amp_var,
                  orient=tk.HORIZONTAL, length=150
                  ).grid(row=10, column=1, padx=4, pady=2)

        ttk.Label(frame, text="Частота, Гц:").grid(row=11, column=0,
                                                   sticky=tk.E, padx=4)
        self.rt_mod_freq_var = tk.DoubleVar(value=1.5)
        # Upper bound: WCAG 2.3.1, at most three flashes per second.
        ttk.Scale(frame, from_=0.2, to=3.0, variable=self.rt_mod_freq_var,
                  orient=tk.HORIZONTAL, length=150
                  ).grid(row=11, column=1, padx=4, pady=2)

        ttk.Label(frame, text="Форма:").grid(row=12, column=0,
                                             sticky=tk.E, padx=4)
        self.rt_mod_wave_var = tk.StringVar(value="Синус")
        ttk.Combobox(frame, textvariable=self.rt_mod_wave_var,
                     values=["Синус", "Трикутник", "Меандр"],
                     state="readonly", width=16, font=FONT_BASE
                     ).grid(row=12, column=1, padx=4, pady=2)

        ttk.Separator(frame, orient=tk.HORIZONTAL).grid(
            row=13, column=0, columnspan=2, sticky=tk.EW, pady=6)

        self.rt_button = ttk.Button(frame, text="Старт",
                                    style='Accent.TButton',
                                    command=self.toggle_filter)
        self.rt_button.grid(row=14, column=0, columnspan=2,
                            sticky=tk.EW, padx=4, pady=6)

        self.rt_status_var = tk.StringVar(value="Зупинено.")
        ttk.Label(frame, textvariable=self.rt_status_var,
                  style='Muted.TLabel', anchor=tk.CENTER, justify=tk.CENTER,
                  wraplength=280).grid(row=15, column=0, columnspan=2,
                                       sticky=tk.EW)

        panel.protocol("WM_DELETE_WINDOW", self._close_filter_panel)

        # The panel itself must be excluded from capture: this way the
        # user sees the REAL panel on top of the overlay, not its
        # colour-filtered copy (and no double image).
        panel.update_idletasks()
        self.screen_filter = ScreenFilter(
            _PanelSettings(self),
            on_status=lambda msg: self.root.after(0, self.rt_status_var.set,
                                                  msg),
            on_stopped=self._on_filter_stopped)
        try:
            hwnd = ctypes.windll.user32.GetParent(panel.winfo_id())
            self.screen_filter.panel_hwnd = hwnd
            capture.exclude_from_capture(hwnd)
        except Exception as e:
            log(f"panel affinity failed: {e}")

    def _close_filter_panel(self):
        if getattr(self, 'screen_filter', None):
            self.screen_filter.stop()
        if getattr(self, 'filter_panel', None):
            self.filter_panel.destroy()
            self.filter_panel = None

    def toggle_filter(self):
        self.screen_filter.toggle()
        self.rt_button.config(
            text="Стоп" if self.screen_filter.running else "Старт")

    def _on_filter_stopped(self):
        # HighGUI can leave Tk surfaces stale after a fullscreen window
        # disappears; force a repaint of both windows.
        self.root.after(0, lambda: self.rt_button.config(text="Старт"))
        self.root.after(0, self._force_redraw)

    def _force_redraw(self):
        """Ask Tk to repaint everything (used after HighGUI windows go)."""
        try:
            self.root.update_idletasks()
            panel = getattr(self, 'filter_panel', None)
            if panel and panel.winfo_exists():
                panel.update_idletasks()
        except Exception:
            pass

    def _refresh_monitors(self, reload_dxcam=False):
        """Refresh the monitor list for the filter panel."""
        if reload_dxcam:
            if getattr(self, 'screen_filter', None)                     and self.screen_filter.running:
                messagebox.showwarning(
                    "Увага", "Спочатку зупиніть фільтр, потім оновіть список.")
                return
            capture.reload_dxcam()

        labels = capture.monitor_labels()
        self.rt_monitor_combo['values'] = labels
        if not self.rt_monitor_var.get() or                 self.rt_monitor_var.get() not in labels:
            self.rt_monitor_combo.current(0)

    def open_cvd_test(self):
        """Launch the CVD screening test wizard."""
        CVDTestWizard(self)

    # ------------------------------------------------------------------
    # Automatic correction-gain selection
    # ------------------------------------------------------------------

    def optimal_alpha(self, image, cvd_type, severity, k=8):
        """Correction gain maximising the minimum perceived distance."""
        return color.optimal_alpha(image, cvd_type, severity, k=k,
                                   fallback=self.alpha_var.get())

    def auto_alpha(self):
        """Auto-α for the currently loaded still image."""
        if self.original_image is None:
            messagebox.showwarning("Увага", "Спочатку завантажте зображення.")
            return

        self._set_status("Підбір α: аналіз палітри зображення...")
        cvd_type = self.cvd_type_var.get()
        severity = self.severity_var.get()

        best_alpha, best_score = self.optimal_alpha(
            self.original_image, cvd_type, severity)

        self.alpha_var.set(best_alpha)
        log(f"auto-alpha: {best_alpha:.2f} (min pairwise dE00 "
            f"{best_score:.2f}, type={cvd_type})")
        self._set_status(f"Авто-α = {best_alpha:.2f} "
                         f"(мін. попарна розрізнюваність ΔE₀₀ = "
                         f"{best_score:.2f}). Обробка...")
        self.process_image()



    def get_cvd_matrix(self, cvd_type, severity):
        """Machado CVD simulation matrix M (perception model)."""
        return color.get_cvd_matrix(cvd_type, severity)

    def get_error_shift_matrix(self, cvd_type):
        """Fidaner error redistribution matrix S."""
        return color.get_error_shift_matrix(cvd_type)

    def get_daltonization_matrix(self, cvd_type, severity, alpha=1.0):
        """Effective daltonization matrix D(alpha) = I + alpha*S*(I - M)."""
        return color.get_daltonization_matrix(cvd_type, severity, alpha)

    def process_pixel_cpu(self, image, cvd_matrix):
        """Per-pixel CPU processing."""
        height, width = image.shape[:2]
        result = np.zeros_like(image, dtype=np.float32)

        for y in range(height):
            for x in range(width):
                b, g, r = image[y, x].astype(np.float32) / 255.0
                rgb = np.array([r, g, b])
                transformed = cvd_matrix @ rgb
                transformed = np.clip(transformed, 0, 1)
                result[y, x] = [transformed[2], transformed[1], transformed[0]]

        return (result * 255).astype(np.uint8)

    def process_matrix_cpu(self, image, cvd_matrix):
        """Matrix CPU processing."""
        img_float = image.astype(np.float32) / 255.0
        img_rgb   = cv2.cvtColor(img_float, cv2.COLOR_BGR2RGB)

        height, width = img_rgb.shape[:2]
        pixels      = img_rgb.reshape(-1, 3)
        transformed = pixels @ cvd_matrix.T
        transformed = np.clip(transformed, 0, 1)

        result_rgb = transformed.reshape(height, width, 3)
        result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
        return (result_bgr * 255).astype(np.uint8)

    def process_pixel_gpu(self, image, cvd_matrix):
        """Per-pixel GPU processing.

        Uses Numba CUDA when available; otherwise falls back to the CuPy
        RawKernel, which is the same per-pixel formulation and keeps this
        benchmark usable without a CUDA toolkit for Numba.
        """
        if not NUMBA_AVAILABLE and CVD_KERNEL is not None:
            h, w = image.shape[:2]
            # The kernel works in the image's own channel order, so feed
            # it the BGR-permuted matrix.
            m_bgr = color.to_bgr(cvd_matrix)
            src = cp.asarray(image)
            dst = cp.empty_like(src)
            cvd_kernel_apply(src, dst, m_bgr, h * w)
            cp.cuda.Stream.null.synchronize()
            return cp.asnumpy(dst)

        from numba import cuda
        import math

        height, width = image.shape[:2]

        @cuda.jit
        def kernel(img, result, matrix):
            x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
            y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

            if x < img.shape[1] and y < img.shape[0]:
                b = img[y, x, 0] / 255.0
                g = img[y, x, 1] / 255.0
                r = img[y, x, 2] / 255.0

                new_r = matrix[0, 0]*r + matrix[0, 1]*g + matrix[0, 2]*b
                new_g = matrix[1, 0]*r + matrix[1, 1]*g + matrix[1, 2]*b
                new_b = matrix[2, 0]*r + matrix[2, 1]*g + matrix[2, 2]*b

                result[y, x, 0] = int(max(0.0, min(1.0, new_b)) * 255)
                result[y, x, 1] = int(max(0.0, min(1.0, new_g)) * 255)
                result[y, x, 2] = int(max(0.0, min(1.0, new_r)) * 255)

        d_image  = cuda.to_device(image)
        d_matrix = cuda.to_device(cvd_matrix)
        d_result = cuda.device_array((height, width, 3), dtype=np.uint8)

        threads_per_block = (16, 16)
        blocks_per_grid   = (math.ceil(width / 16), math.ceil(height / 16))
        kernel[blocks_per_grid, threads_per_block](d_image, d_result, d_matrix)
        return d_result.copy_to_host()

    def process_matrix_gpu_cached(self, cvd_matrix, cache_key):
        """Optimised matrix GPU processing with persistent cache."""
        if self.img_gpu_cached is None:
            self._set_status("Завантаження зображення у відеопам'ять…")
            self.img_gpu_cached = cp.asarray(self.original_image, dtype=cp.float32) / 255.0

        if cache_key not in self.matrix_gpu_cache:
            self.matrix_gpu_cache[cache_key] = cp.asarray(cvd_matrix, dtype=cp.float32)

        matrix_gpu     = self.matrix_gpu_cache[cache_key]
        img_rgb_gpu    = self.img_gpu_cached[:, :, ::-1]
        result_rgb_gpu = cp.einsum('hwc,dc->hwd', img_rgb_gpu, matrix_gpu)
        result_rgb_gpu = cp.clip(result_rgb_gpu, 0, 1)
        result_bgr_gpu = result_rgb_gpu[:, :, ::-1]
        result_gpu     = (result_bgr_gpu * 255).astype(cp.uint8)

        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(result_gpu)


class CVDTestWizard:
    """Tk presentation of the screening procedure (logic in cvd.screening).

    Four dot patches are shown, one displaced along the tested confusion
    line; the staircase decides how far. Every dot gets random luminance
    jitter, so the target can be identified only by chromaticity (the
    Ishihara principle).

    This is a SCREENING procedure on an uncalibrated monitor, not a
    medical diagnosis - stated to the user on the intro screen.
    """

    def __init__(self, app):
        self.app = app
        self.win = tk.Toplevel(app.root)
        self.win.configure(background=app.theme['bg'])
        app.themed_toplevels.append(self.win)
        self.win.title("Тест колірного зору (скринінг)")

        # Shrink the stimulus canvas on small screens so the answer
        # button never falls below the visible area.
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        self.cw = min(740, int(sw * 0.55))
        self.ch = min(500, int(sh * 0.50))
        # Size is set per screen by _fit_window(): the intro text needs
        # far more height than the stimulus view, so one fixed geometry
        # cannot serve both.
        self.win.resizable(True, True)

        self.stair = CVDStaircase()
        self.rng = self.stair.rng

        self._build_intro()

    # -------------------------------------------------- UI scaffolding
    def _clear(self):
        for w in self.win.winfo_children():
            w.destroy()

    def _fit_window(self):
        """Resize to what the current screen actually needs.

        Each screen has a different natural height (the intro text is
        much taller than the stimulus view), so the geometry is
        recomputed after every rebuild and capped to the display.
        """
        self.win.update_idletasks()
        sw = self.win.winfo_screenwidth()
        sh = self.win.winfo_screenheight()
        w = min(self.win.winfo_reqwidth(), int(sw * 0.95))
        h = min(self.win.winfo_reqheight(), int(sh * 0.90))
        self.win.minsize(min(420, w), min(320, h))
        self.win.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}"
                          f"+{max(0, (sh - h) // 3)}")

    def _build_intro(self):
        self._clear()
        f = ttk.Frame(self.win, padding=20)
        f.pack(fill=tk.BOTH, expand=True)

        # The button is packed to the BOTTOM first, so it keeps its place
        # even if the text above turns out taller than expected.
        ttk.Button(f, text="Почати тест", style='Accent.TButton',
                   command=self._start_axis).pack(side=tk.BOTTOM, pady=(14, 0))

        ttk.Label(f, text="Тест колірного зору", style='Title.TLabel'
                  ).pack(anchor=tk.W)
        text = (
            "Показуватимуться чотири плями з кольорових точок — одна "
            "відрізняється відтінком.\n"
            "Клацніть по ній. Якщо різниці не видно — натисніть "
            "«Не бачу відмінності».\n\n"
            "Яскравість точок випадкова, тож орієнтуйтесь лише на колір.\n"
            "Три серії, разом 25–35 спроб, близько 2–3 хвилин.\n\n"
            "Це скринінг на некаліброваному моніторі, а не медична "
            "діагностика."
        )
        ttk.Label(f, text=text, font=FONT_LABEL, justify=tk.LEFT,
                  wraplength=self.cw - 40).pack(anchor=tk.W, pady=(10, 0))
        self._fit_window()

    def _build_trial_ui(self):
        self._clear()
        top = ttk.Frame(self.win, padding="8")
        top.pack(fill=tk.X)
        self.progress_var = tk.StringVar()
        ttk.Label(top, textvariable=self.progress_var, font=FONT_BOLD
                  ).pack(side=tk.LEFT, padx=8)

        bottom = ttk.Frame(self.win, padding="8")
        bottom.pack(side=tk.BOTTOM)
        ttk.Button(bottom, text="Не бачу відмінності",
                   command=lambda: self._answer(None)).pack()

        # The stimulus backdrop stays a FIXED neutral grey in both themes:
        # the test measures chromatic thresholds against a controlled
        # background, so theming it would change the measurement itself.
        self.canvas = tk.Canvas(self.win, width=self.cw, height=self.ch,
                                bg='#8C8C8C', highlightthickness=0)
        self.canvas.pack(padx=16, pady=4)
        self.canvas.bind("<Button-1>", self._on_click)
        self._fit_window()

    # -------------------------------------------------- test flow
    def _start_axis(self):
        self._build_trial_ui()
        self._next_trial()

    def _next_trial(self):
        trial = self.stair.next_trial()
        self.progress_var.set(
            f"Серія {trial['axis_idx'] + 1}/3 "
            f"({color.UA_CVD_SHORT[trial['axis']]})   "
            f"спроба {trial['trial']}/{self.stair.MAX_TRIALS}")

        self.canvas.delete("all")
        # 2x2 grid of dot patches
        pw, ph, gap = (self.cw - 20 - 16) // 2, (self.ch - 20 - 16) // 2, 16
        for p in range(4):
            px = 10 + (p % 2) * (pw + gap)
            py = 10 + (p // 2) * (ph + gap)
            col = trial['target'] if p == trial['target_patch']                 else trial['base']
            for _ in range(self.stair.DOTS_PER_PATCH):
                r = self.rng.integers(4, 10)
                x = self.rng.integers(px + r, px + pw - r)
                y = self.rng.integers(py + r, py + ph - r)
                # multiplicative luminance jitter: brightness is useless
                # as a cue, only chromaticity identifies the target
                lum = 1.0 + self.rng.uniform(-self.stair.LUM_JITTER,
                                             self.stair.LUM_JITTER)
                c = np.clip(col * lum, 0, 1)
                hexc = '#%02x%02x%02x' % tuple(int(v * 255) for v in c)
                self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                        fill=hexc, outline='')

    def _on_click(self, event):
        pw, ph, gap = (self.cw - 20 - 16) // 2, (self.ch - 20 - 16) // 2, 16
        col = 0 if event.x < 10 + pw + gap // 2 else 1
        row = 0 if event.y < 10 + ph + gap // 2 else 1
        self._answer(row * 2 + col)

    def _answer(self, picked):
        if self.stair.answer(picked) == 'done':
            self._show_results()
        else:
            self._next_trial()

    # -------------------------------------------------- results

    def _show_results(self):
        self._clear()
        f = ttk.Frame(self.win, padding=20)
        f.pack(fill=tk.BOTH, expand=True)

        # Buttons anchored to the bottom before anything else is packed,
        # so they stay reachable regardless of the text height above.
        btns = ttk.Frame(f)
        btns.pack(side=tk.BOTTOM, pady=(14, 0))
        ttk.Button(btns, text="Застосувати параметри", style='Accent.TButton',
                   command=self._apply).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns, text="Пройти ще раз",
                   command=self._restart).pack(side=tk.LEFT, padx=5)
        ttk.Button(btns, text="Закрити",
                   command=self.win.destroy).pack(side=tk.LEFT, padx=5)

        ttk.Label(f, text="Результати тесту", style='Title.TLabel'
                  ).pack(anchor=tk.W, pady=(0, 10))

        best_axis, best_sev, alpha, normal, severities = self.stair.result()
        self.rec = (best_axis, best_sev, alpha)

        rows = "\n".join(
            f"   {UA_CVD[a]:14s}  поріг {self.stair.thresholds[a]:.3f}   "
            f"ступінь {severities[a]:.2f}"
            for a in self.stair.AXES)

        if normal:
            verdict = ("Суттєвих порушень колірного сприйняття не виявлено.\n"
                       "Корекція не потрібна (ступінь 0).")
        else:
            verdict = (f"Найімовірніший тип: {UA_CVD[best_axis]} "
                       f"(ступінь ≈ {best_sev:.2f}).\n"
                       f"Рекомендовані параметри: тип {best_axis}, "
                       f"ступінь {best_sev:.2f}, α {alpha:.1f}\n"
                       f"(для конкретного зображення уточнюйте через Авто-α).")

        ttk.Label(f, text=rows, font=FONT_MONO, justify=tk.LEFT
                  ).pack(anchor=tk.W, pady=4)
        ttk.Label(f, text=verdict, font=FONT_LABEL, justify=tk.LEFT,
                  wraplength=self.cw - 40).pack(anchor=tk.W, pady=8)
        ttk.Label(f, text="Результат є орієнтовним скринінгом, "
                          "а не медичним діагнозом.",
                  style='Sub.TLabel', justify=tk.LEFT,
                  wraplength=self.cw - 40).pack(anchor=tk.W)
        self._fit_window()

    def _apply(self):
        cvd_type, severity, alpha = self.rec
        self.app.cvd_type_var.set(cvd_type)
        self.app.severity_var.set(severity)
        self.app.alpha_var.set(alpha)
        self.app._set_status(
            f"Параметри з тесту застосовано: {UA_CVD[cvd_type]}, "
            f"ступінь {severity:.2f}, α {alpha:.1f}")
        self.win.destroy()

    def _restart(self):
        self.stair.reset()
        self._build_intro()


def main():
    # Per-monitor awareness is claimed by cvd.capture at import time;
    # without it Windows bitmap-stretches the window at 125-150% scaling.
    # Tk still needs the scale factor to size fonts and widgets itself.
    scaling = 1.0
    if sys.platform == 'win32':
        try:
            scaling = ctypes.windll.user32.GetDpiForSystem() / 96.0
        except Exception:
            pass

    root = tk.Tk()
    if scaling > 1.01:
        # tk points-per-pixel; keeps fonts and widgets crisp and
        # correctly sized on high-DPI displays.
        root.tk.call('tk', 'scaling', scaling * 1.333)
    app = CVDComparisonApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()