"""
Stage 8: Comparison GUI for CVD Simulation and Daltonization

Four synchronized views:
  1. Original image
  2. CVD simulation (Machado model)      - what the CVD user perceives
  3. Daltonization (correction)          - the corrected image
  4. Verification                        - how the CVD user perceives
                                           the corrected image

All three transforms are linear operators derived from the Machado
simulation matrix M and the Fidaner error-shift matrix S:

  Simulation:    M
  Daltonization: D = I + S @ (I - M)
  Verification:  M @ D
"""

import cv2
import numpy as np
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import threading
import warnings
import os
import sys
import ctypes

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Minimal console logger
# ---------------------------------------------------------------------------
def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")

# Delayed status callback — set after UI is ready
_status_callback = None

def set_status(msg):
    if _status_callback:
        _status_callback(msg)

# Bind the process to the adapter driving the display BEFORE CUDA loads.
# Loading the CUDA runtime first moves the process onto the discrete GPU,
# after which DXGI Desktop Duplication fails with DXGI_ERROR_UNSUPPORTED
# (0x887A0004) for a display attached to the integrated one. Creating and
# releasing a duplication interface here settles the binding for the
# lifetime of the process, and capture then coexists with CUDA.
if sys.platform == 'win32':
    try:
        import dxcam as _dxcam_warmup
        _warm_cam = _dxcam_warmup.create(output_color="BGR")
        if _warm_cam is not None:
            _warm_cam.release()
        del _warm_cam
    except Exception as _e:
        log(f"capture warm-up skipped: {_e}")

# Check GPU libraries
log("starting up")
_gpu_error = None
CUPY_AVAILABLE = False
try:
    import cupy as cp
    log("cupy imported, initialising gpu...")
    # The first allocation is what actually loads the CUDA runtime, so
    # failures surface here, not at import time.
    for _ in range(5):
        _test = cp.random.random((1000, 1000), dtype=cp.float32)
        _result = cp.matmul(_test, _test)
        _ = cp.asnumpy(_result)
    cp.cuda.Stream.null.synchronize()
    CUPY_AVAILABLE = True
    log("gpu warm-up done")
    _gpu_warmup_msg = "GPU готовий."
except ImportError as e:
    # Two very different situations share this exception type: CuPy is
    # genuinely absent, or CuPy is installed but its CUDA libraries
    # cannot be loaded (wrong cupy-cudaXXx build, missing/old driver,
    # or a .venv copied from another machine).
    if 'cp' in dir():
        _gpu_error = (f"CuPy встановлено, але CUDA не завантажується: {e}")
        log(f"cupy present but CUDA unavailable: {e}")
        _gpu_warmup_msg = ("CuPy встановлено, але CUDA недоступна — "
                           "працюємо на CPU. Деталі: python check_env.py")
    else:
        _gpu_error = f"CuPy не встановлено: {e}"
        log("cupy not installed, gpu disabled")
        _gpu_warmup_msg = "CuPy не встановлено — прискорення GPU вимкнено."
except Exception as e:
    _gpu_error = f"{type(e).__name__}: {e}"
    log(f"gpu init failed: {type(e).__name__}: {str(e)[:200]}")
    _gpu_warmup_msg = (f"GPU недоступний ({type(e).__name__}) — "
                       f"працюємо на CPU.")

try:
    from numba import cuda
    NUMBA_AVAILABLE = cuda.is_available()
    log(f"numba cuda available: {NUMBA_AVAILABLE}")
except Exception:
    NUMBA_AVAILABLE = False
    log("numba not found")

# ---------------------------------------------------------------------------
# CUDA kernels (CuPy)
# ---------------------------------------------------------------------------
# The generic path (cast to float32 -> matmul -> clip -> cast back) needs two
# temporary float32 buffers; at 4K that is ~95 MB written and read twice, and
# memory bandwidth, not arithmetic, dominates. This kernel reads uint8 and
# writes uint8 in a single pass, which is what a real-time filter needs.
# It also makes the per-pixel GPU method available without Numba.
_CVD_KERNEL_SRC = r'''
extern "C" __global__
void cvd_transform(const unsigned char* src, unsigned char* dst,
                   const float* m, const int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const int p = i * 3;
    const float c0 = src[p], c1 = src[p + 1], c2 = src[p + 2];
    float o0 = m[0] * c0 + m[1] * c1 + m[2] * c2;
    float o1 = m[3] * c0 + m[4] * c1 + m[5] * c2;
    float o2 = m[6] * c0 + m[7] * c1 + m[8] * c2;
    dst[p]     = (unsigned char)fminf(fmaxf(o0, 0.0f), 255.0f);
    dst[p + 1] = (unsigned char)fminf(fmaxf(o1, 0.0f), 255.0f);
    dst[p + 2] = (unsigned char)fminf(fmaxf(o2, 0.0f), 255.0f);
}
'''

CVD_KERNEL = None

# Real-time CLAHE. The costly part at 4K is the per-pixel application,
# not the statistics: the 8x8 grid of LUTs is built on a 1/8-scale
# luminance copy on the CPU (~4 ms, correlation 0.999 against
# cv2.createCLAHE) and only the bilinear LUT lookup runs per pixel here.
# The LUT yields a luminance gain applied to all three channels, which
# preserves chroma ratios without a full LAB round trip.
_CLAHE_KERNEL_SRC = r'''
extern "C" __global__
void clahe_apply(unsigned char* img, const float* luts,
                 const int w, const int h,
                 const int gx, const int gy, const int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const int x = i % w, y = i / w;
    const int p = i * 3;
    const float b = img[p], g = img[p + 1], r = img[p + 2];
    const float l = 0.114f * b + 0.587f * g + 0.299f * r;

    float txf = ((float)x + 0.5f) * gx / w - 0.5f;
    float tyf = ((float)y + 0.5f) * gy / h - 0.5f;
    int x0 = (int)floorf(txf), y0 = (int)floorf(tyf);
    float fx = txf - x0, fy = tyf - y0;
    int x1 = min(max(x0 + 1, 0), gx - 1);
    int y1 = min(max(y0 + 1, 0), gy - 1);
    x0 = min(max(x0, 0), gx - 1);
    y0 = min(max(y0, 0), gy - 1);
    fx = fminf(fmaxf(fx, 0.0f), 1.0f);
    fy = fminf(fmaxf(fy, 0.0f), 1.0f);

    int li = (int)(l + 0.5f);
    li = min(max(li, 0), 255);
    float v00 = luts[(y0 * gx + x0) * 256 + li];
    float v01 = luts[(y0 * gx + x1) * 256 + li];
    float v10 = luts[(y1 * gx + x0) * 256 + li];
    float v11 = luts[(y1 * gx + x1) * 256 + li];
    float nl = (v00 * (1.0f - fx) + v01 * fx) * (1.0f - fy)
             + (v10 * (1.0f - fx) + v11 * fx) * fy;

    float gain = (l > 1.0f) ? (nl / l) : 1.0f;
    img[p]     = (unsigned char)fminf(fmaxf(b * gain, 0.0f), 255.0f);
    img[p + 1] = (unsigned char)fminf(fmaxf(g * gain, 0.0f), 255.0f);
    img[p + 2] = (unsigned char)fminf(fmaxf(r * gain, 0.0f), 255.0f);
}
'''

CLAHE_KERNEL = None


def clahe_luts(frame_bgr, gx=8, gy=8, clip_limit=2.0, step=8):
    """8x8 grid of CLAHE LUTs from a strided (cheap) luminance copy."""
    small = frame_bgr[::step, ::step]
    lum = (0.114 * small[:, :, 0] + 0.587 * small[:, :, 1]
           + 0.299 * small[:, :, 2]).astype(np.uint8)
    h, w = lum.shape
    ys = np.linspace(0, h, gy + 1).astype(int)
    xs = np.linspace(0, w, gx + 1).astype(int)
    luts = np.empty((gy, gx, 256), np.float32)
    for j in range(gy):
        for i in range(gx):
            tile = lum[ys[j]:ys[j + 1], xs[i]:xs[i + 1]]
            if tile.size == 0:
                luts[j, i] = np.arange(256, dtype=np.float32)
                continue
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float32)
            limit = max(1.0, clip_limit * tile.size / 256.0)
            excess = np.maximum(hist - limit, 0).sum()
            hist = np.minimum(hist, limit) + excess / 256.0
            cdf = np.cumsum(hist)
            luts[j, i] = ((cdf - cdf[0])
                          / max(cdf[-1] - cdf[0], 1e-6) * 255.0)
    return luts


if CUPY_AVAILABLE:
    try:
        CVD_KERNEL = cp.RawKernel(_CVD_KERNEL_SRC, 'cvd_transform')
        # Compile now so failures surface at startup, not mid-stream.
        _probe_src = cp.zeros((4, 3), cp.uint8)
        _probe_dst = cp.empty((4, 3), cp.uint8)
        _probe_m = cp.asarray(np.eye(3, dtype=np.float32).ravel())
        CVD_KERNEL((1,), (4,), (_probe_src, _probe_dst, _probe_m, 4))
        cp.cuda.Stream.null.synchronize()
        log("cuda kernel compiled")
    except Exception as e:
        CVD_KERNEL = None
        log(f"cuda kernel unavailable, using generic path: "
            f"{type(e).__name__}")
    try:
        CLAHE_KERNEL = cp.RawKernel(_CLAHE_KERNEL_SRC, 'clahe_apply')
        _pimg = cp.zeros((2, 2, 3), cp.uint8)
        _pl = cp.asarray(np.tile(np.arange(256, dtype=np.float32), 64))
        CLAHE_KERNEL((1,), (4,), (_pimg, _pl, 2, 2, 8, 8, 4))
        cp.cuda.Stream.null.synchronize()
        log("clahe kernel compiled")
    except Exception as e:
        CLAHE_KERNEL = None
        log(f"clahe kernel unavailable: {type(e).__name__}")


def clahe_kernel_apply(img_gpu, luts_gpu, w, h, gx=8, gy=8):
    """Apply the CLAHE LUT grid in place on GPU."""
    n = w * h
    threads = 256
    blocks = (n + threads - 1) // threads
    CLAHE_KERNEL((blocks,), (threads,),
                 (img_gpu, luts_gpu, w, h, gx, gy, n))


def cvd_kernel_apply(src_gpu, dst_gpu, matrix_bgr, n_pixels):
    """Apply a 3x3 BGR matrix on GPU, uint8 in / uint8 out."""
    m_flat = cp.asarray(np.ascontiguousarray(matrix_bgr, dtype=np.float32)
                        .ravel())
    threads = 256
    blocks = (n_pixels + threads - 1) // threads
    CVD_KERNEL((blocks,), (threads,), (src_gpu, dst_gpu, m_flat, n_pixels))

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

UA_CVD = {'protan': 'протанопія', 'deutan': 'дейтеранопія', 'tritan': 'тританопія'}

# One-line explanation of what each panel is and who it is for.
PANEL_HINTS = {
    'original':      "вхідні дані",
    'simulation':    "M · x  —  як бачить користувач з CVD зараз",
    'daltonization': "D · x  —  що показує система замість оригіналу",
    'verification':  "M · (D · x)  —  як користувач бачить скориговане",
}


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
    _PREF_PATH = os.path.join(os.path.expanduser("~"), ".cvd_app_prefs.json")

    def _load_pref(self, key, default=None):
        try:
            import json
            with open(self._PREF_PATH, 'r', encoding='utf-8') as f:
                return json.load(f).get(key, default)
        except Exception:
            return default

    def _save_pref(self, key, value):
        try:
            import json
            data = {}
            if os.path.exists(self._PREF_PATH):
                with open(self._PREF_PATH, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            data[key] = value
            with open(self._PREF_PATH, 'w', encoding='utf-8') as f:
                json.dump(data, f)
        except Exception as e:
            log(f"pref save failed: {e}")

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
    # Real-time screen filter (Windows)
    # ------------------------------------------------------------------
    # WinAPI constants
    _WDA_EXCLUDEFROMCAPTURE = 0x00000011
    _GWL_EXSTYLE = -20
    _WS_EX_LAYERED = 0x00080000
    _WS_EX_TRANSPARENT = 0x00000020
    _WS_EX_TOOLWINDOW = 0x00000080
    _WS_EX_NOACTIVATE = 0x08000000
    _HWND_TOPMOST = -1
    _SWP_NOMOVE, _SWP_NOSIZE, _SWP_NOACTIVATE = 0x0002, 0x0001, 0x0010
    # BGR<->RGB permutation: pre-permuting the matrix removes the
    # per-frame cvtColor call entirely.
    _P_BGR = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)

    def _exclude_from_capture(self, hwnd, click_through=False):
        """Topmost + excluded from screen capture (+ optional click-through)."""
        user32 = ctypes.windll.user32
        ex = user32.GetWindowLongW(hwnd, self._GWL_EXSTYLE)
        ex |= self._WS_EX_LAYERED | self._WS_EX_TOOLWINDOW
        if click_through:
            # NOACTIVATE: the overlay must never steal activation, so
            # clicking "through" it does not disturb the z-order.
            ex |= self._WS_EX_TRANSPARENT | self._WS_EX_NOACTIVATE
        user32.SetWindowLongW(hwnd, self._GWL_EXSTYLE, ex)
        self._assert_topmost(hwnd)
        return bool(user32.SetWindowDisplayAffinity(
            hwnd, self._WDA_EXCLUDEFROMCAPTURE))

    def _assert_topmost(self, hwnd):
        """Re-assert HWND_TOPMOST without activating the window.

        Activation changes (the user clicking windows under the overlay)
        can push the overlay down the z-order, and OpenCV occasionally
        touches its own window styles - so this is called periodically
        from the filter loop, which is standard practice for overlays.
        """
        ctypes.windll.user32.SetWindowPos(
            hwnd, self._HWND_TOPMOST, 0, 0, 0, 0,
            self._SWP_NOMOVE | self._SWP_NOSIZE | self._SWP_NOACTIVATE)

    def _assert_overlay_z(self, overlay_hwnd):
        """Keep the overlay topmost but directly BELOW the control panel.

        Both windows sit in the topmost band; inserting the overlay
        right after the panel keeps the panel visible and clickable
        (it is capture-excluded, so if the overlay covered it, it
        would simply vanish for the user).
        """
        user32 = ctypes.windll.user32
        panel = getattr(self, 'panel_hwnd', None)
        if panel and user32.IsWindow(panel):
            user32.SetWindowPos(
                overlay_hwnd, panel, 0, 0, 0, 0,
                self._SWP_NOMOVE | self._SWP_NOSIZE | self._SWP_NOACTIVATE)
        else:
            self._assert_topmost(overlay_hwnd)

    def _rt_steps(self):
        """Ordered pipeline steps for the current mode.

        Each item is either ('mat', matrix) or ('clahe',). The order
        mirrors the still-image pipeline: correct first, enhance local
        contrast second, and only then apply the perception model, so
        the verification view shows what the user really receives.
        """
        mode = self.rt_mode_var.get()
        m = self.get_cvd_matrix(self.cvd_type_var.get(),
                                self.severity_var.get())
        p = self._P_BGR
        to_bgr = lambda x: (p @ x @ p).astype(np.float32)
        clahe_on = (self.rt_clahe_var.get()
                    and CLAHE_KERNEL is not None
                    and CVD_KERNEL is not None)

        if mode == "Симуляція":
            # Simulation is a perception model, never contrast-enhanced.
            return [('mat', to_bgr(m))]

        d = self.get_daltonization_matrix(self.cvd_type_var.get(),
                                          self.severity_var.get(),
                                          self.alpha_var.get())
        steps = [('mat', to_bgr(d))]
        if clahe_on:
            steps.append(('clahe',))
        if mode == "Верифікація":
            steps.append(('mat', to_bgr(m)))
        return steps

    def _rt_matrices_bgr(self):
        """Matrices to apply, in order, for the current mode (BGR space).

        Verification returns TWO matrices rather than the product M·D,
        because the intermediate must be clipped to the display gamut:
        the CVD user perceives the corrected image as the monitor can
        actually show it. Around 8% of channels fall outside [0,1] after
        daltonization, so skipping the intermediate clip misrepresents
        perception by up to ~13% per channel.
        """
        mode = self.rt_mode_var.get()
        m = self.get_cvd_matrix(self.cvd_type_var.get(),
                                self.severity_var.get())
        p = self._P_BGR
        to_bgr = lambda x: (p @ x @ p).astype(np.float32)

        if mode == "Симуляція":
            return [to_bgr(m)]
        d = self.get_daltonization_matrix(self.cvd_type_var.get(),
                                          self.severity_var.get(),
                                          self.alpha_var.get())
        if mode == "Дальтонізація":
            return [to_bgr(d)]
        return [to_bgr(d), to_bgr(m)]   # Верифікація

    def _rt_matrix_bgr(self, alpha=None):
        """Single effective matrix (kept for the modulation path).

        alpha overrides the slider value (used by the temporal
        modulation mode, which varies alpha frame by frame).
        """
        mode = self.rt_mode_var.get()
        if alpha is None:
            alpha = self.alpha_var.get()
        m = self.get_cvd_matrix(self.cvd_type_var.get(),
                                self.severity_var.get())
        if mode == "Симуляція":
            eff = m
        else:
            d = self.get_daltonization_matrix(self.cvd_type_var.get(),
                                              self.severity_var.get(),
                                              alpha)
            eff = d if mode == "Дальтонізація" else m @ d
        return (self._P_BGR @ eff @ self._P_BGR).astype(np.float32)

    def _modulated_alpha(self, t):
        """Time-varying correction gain for contour enhancement.

        Rationale: a dichromat loses a *chromatic* dimension but retains
        normal temporal sensitivity. Varying alpha moves each colour by
        an amount proportional to its error term S(I-M)rgb - so colours
        the user confuses shimmer, while colours already perceived
        correctly stay nearly still. The boundary between confusable
        regions therefore acquires temporal contrast, and the visual
        system extracts the contour from motion instead of colour:
        information is shifted from the chromatic channel into the
        temporal one.

        Frequency is deliberately capped at 4 Hz, well below the 15-20 Hz
        band associated with photosensitive responses, and modulation is
        opt-in and off by default.
        """
        amp = self.rt_mod_amp_var.get()
        freq = self.rt_mod_freq_var.get()
        wave = self.rt_mod_wave_var.get()
        phase = (t * freq) % 1.0
        if wave == "Синус":
            osc = np.sin(2 * np.pi * phase)
        elif wave == "Трикутник":
            osc = 4 * abs(phase - 0.5) - 1
        else:  # Меандр
            osc = 1.0 if phase < 0.5 else -1.0
        return float(np.clip(self.alpha_var.get() + amp * osc, 0.0, 2.5))

    @staticmethod
    def _draw_cursor(frame, x, y):
        """DXGI does not capture the hardware cursor - draw one."""
        h, w = frame.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        pts = np.array([[x, y], [x, y + 17], [x + 4, y + 13],
                        [x + 8, y + 20], [x + 11, y + 19],
                        [x + 7, y + 12], [x + 13, y + 12]], np.int32)
        cv2.fillPoly(frame, [pts], (255, 255, 255))
        cv2.polylines(frame, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)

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
        ttk.Scale(frame, from_=0.2, to=4.0, variable=self.rt_mod_freq_var,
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
        self.panel_hwnd = None
        try:
            hwnd = ctypes.windll.user32.GetParent(panel.winfo_id())
            self.panel_hwnd = hwnd
            self._exclude_from_capture(hwnd, click_through=False)
        except Exception as e:
            log(f"panel affinity failed: {e}")

    def _close_filter_panel(self):
        self.rt_running = False
        if getattr(self, 'filter_panel', None):
            self.filter_panel.destroy()
            self.filter_panel = None

    def toggle_filter(self):
        if getattr(self, 'rt_running', False):
            self.rt_running = False
            self.rt_button.config(text="Старт")
            return
        self.rt_running = True
        self.rt_button.config(text="Стоп")
        threading.Thread(target=self._filter_thread, daemon=True).start()

    def _filter_thread(self):
        """Capture -> process -> overlay loop. All cv2 GUI calls stay in
        this single thread."""
        try:
            import dxcam
        except ImportError:
            self.rt_running = False
            self.root.after(0, lambda: messagebox.showerror(
                "Помилка", "Встановіть dxcam:\npip install dxcam"))
            self.root.after(0, lambda: self.rt_button.config(text="Старт"))
            return

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

        mon_idx = max(0, self.rt_monitor_combo.current())
        outputs = getattr(self, 'rt_outputs', None) or self._dxcam_outputs()
        rects = getattr(self, 'rt_monitor_rects', None) or \
            self._enum_monitor_rects()

        def try_create(dev, out):
            try:
                cam = dxcam.create(device_idx=dev, output_idx=out,
                                   output_color="BGR")
                if cam is not None:
                    log(f"dxcam.create OK: device={dev} output={out}")
                return cam
            except Exception as e:
                log(f"dxcam.create failed (dev={dev}, out={out}): {e}")
                return None

        def create_any():
            """Chosen output first, then brute-force every (dev, out)
            pair - required on hybrid iGPU+dGPU systems, where DXGI
            duplication works only on the adapter driving the output
            (others raise DXGI_ERROR_UNSUPPORTED, 0x887A0004)."""
            cand = []
            if outputs and mon_idx < len(outputs):
                o = outputs[mon_idx]
                cand.append((o['dev'], o['out']))
            cand += [(o['dev'], o['out']) for o in outputs]
            cand += [(d, o) for d in range(3) for o in range(3)]
            seen = set()
            for dev, out in cand:
                if (dev, out) in seen:
                    continue
                seen.add((dev, out))
                cam = try_create(dev, out)
                if cam is not None:
                    return cam, dev, out
            return None, None, None

        camera, used_dev, used_out = create_any()
        if camera is None:
            # Stale DXGI enumeration (monitor un/plugged) - reload & retry
            try:
                import importlib
                importlib.reload(dxcam)
                log("dxcam auto-reloaded after create failure")
                outputs = self._dxcam_outputs()
                camera, used_dev, used_out = create_any()
            except Exception as e:
                log(f"dxcam auto-reload failed: {e}")
        if camera is None:
            self.rt_running = False
            self.root.after(0, lambda: messagebox.showerror(
                "Помилка",
                "Не вдалося створити захоплення екрана на жодному "
                "адаптері.\nНатисніть ⟳ біля вибору монітора та спробуйте "
                "ще раз;\nякщо не допоможе — перезапустіть застосунок."))
            self.root.after(0, lambda: self.rt_button.config(text="Старт"))
            return

        # Window placement: match a GDI rect to the captured output by
        # resolution (+primary flag); fall back to the primary monitor.
        mon_rect = rects[0]
        cap_w, cap_h = camera.width, camera.height
        matched = [r for r in rects if r[2] == cap_w and r[3] == cap_h]
        if len(matched) == 1:
            mon_rect = matched[0]
        elif matched:
            prim = [r for r in matched if r[4]]
            mon_rect = prim[0] if prim else matched[0]

        use_gpu = CUPY_AVAILABLE
        gpu_buf = None  # (shape, in8, f32, o32, o8) preallocated once
        win = "CVD Screen Filter"
        # NOTE: cv2.WINDOW_OPENGL is deliberately NOT used. It creates an
        # OpenGL context inside this process, which on Windows leaves Tk
        # widgets unpainted (black until hovered) because both fight over
        # the same drawing surface. GDI is a little slower but correct.
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        # Place the window on the SELECTED monitor before going
        # fullscreen (fullscreen applies to the monitor it is on).
        cv2.moveWindow(win, mon_rect[0] + 10, mon_rect[1] + 10)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

        overlay_ready = False
        overlay_hwnd = None
        matrix_key, steps, matrices_gpu = None, None, None
        luts_gpu, t_luts, auto_thumb = None, 0.0, None
        pinned_out = None
        t_auto = 0.0
        t_mod_start = time.perf_counter()
        mod_alpha = self.alpha_var.get()
        last_frame = None
        frames, t_fps = 0, time.perf_counter()
        proc_acc = grab_acc = show_acc = 0.0
        try:
            import ctypes.wintypes as wt
            pt = wt.POINT()
        except Exception:
            pt = None

        log(f"screen filter started (device={used_dev} output={used_out}, "
            f"{camera.width}x{camera.height})")
        self.root.after(0, self.rt_status_var.set,
                        f"Захоплення: адаптер {used_dev}, вихід {used_out}, "
                        f"{camera.width}×{camera.height}")
        no_frame_since = time.perf_counter()
        try:
            while self.rt_running:
                # Non-blocking capture: grab() returns None when the
                # screen has not changed - and, unlike the blocking
                # get_latest_frame(), never hangs the thread if the
                # capture silently dies (e.g. after display changes).
                t_grab = time.perf_counter()
                frame = camera.grab()
                grab_acc += (time.perf_counter() - t_grab) * 1000.0
                if frame is None:
                    # Modulation must keep animating even when the screen
                    # is static, so re-render the previous frame; without
                    # modulation an unchanged screen needs no work.
                    if self.rt_modulate_var.get() and last_frame is not None:
                        frame = last_frame
                    else:
                        cv2.waitKey(1)
                        if overlay_hwnd:
                            self._assert_overlay_z(overlay_hwnd)
                        if time.perf_counter() - no_frame_since > 5.0:
                            self.root.after(
                                0, self.rt_status_var.set,
                                "Немає кадрів ≥5 с — зупиніть фільтр "
                                "і натисніть ⟳ (зміна конфігурації "
                                "моніторів).")
                            no_frame_since = time.perf_counter()
                        time.sleep(0.004)
                        continue
                else:
                    last_frame = frame
                    no_frame_since = time.perf_counter()

                # Content-adaptive gain: re-analyse the screen palette
                # about once per second and ease alpha toward the optimum.
                if (self.rt_autoalpha_var.get()
                        and not self.rt_modulate_var.get()
                        and time.perf_counter() - t_auto > 1.0):
                    t_auto = time.perf_counter()
                    # Skip unchanged screens: without this, alpha keeps
                    # drifting on a still image and the colours visibly
                    # crawl even though nothing on screen moved.
                    thumb = frame[::32, ::32].astype(np.int16)
                    changed = (auto_thumb is None
                               or thumb.shape != auto_thumb.shape
                               or np.abs(thumb - auto_thumb).mean() > 2.0)
                    if changed:
                        auto_thumb = thumb
                        try:
                            a_new, _ = self.optimal_alpha(
                                frame, self.cvd_type_var.get(),
                                self.severity_var.get(), k=6)
                            a_cur = self.alpha_var.get()
                            # Dead zone: ignore small differences so the
                            # gain settles instead of oscillating.
                            if abs(a_new - a_cur) > 0.15:
                                a_mix = round(a_cur + 0.5 * (a_new - a_cur), 2)
                                self.root.after(0, self.alpha_var.set, a_mix)
                        except Exception as e:
                            log(f"auto-alpha (screen) failed: {e}")

                # CLAHE statistics: refreshed a few times per second from
                # a 1/8-scale copy. The per-pixel apply stays on the GPU.
                if (self.rt_clahe_var.get() and CLAHE_KERNEL is not None
                        and use_gpu and CVD_KERNEL is not None
                        and time.perf_counter() - t_luts > 0.2):
                    t_luts = time.perf_counter()
                    try:
                        luts_gpu = cp.asarray(clahe_luts(frame).ravel())
                    except Exception as e:
                        log(f"clahe luts failed: {e}")
                        luts_gpu = None

                # Recompute matrices only when settings change.
                # With temporal modulation the gain changes every frame,
                # so they are rebuilt each iteration (a 3x3 rebuild is
                # negligible next to the per-pixel transform).
                if self.rt_modulate_var.get():
                    mod_alpha = self._modulated_alpha(
                        time.perf_counter() - t_mod_start)
                    steps = [('mat', self._rt_matrix_bgr(mod_alpha))]
                    matrices_gpu = None
                    matrix_key = None
                else:
                    key = (self.rt_mode_var.get(), self.cvd_type_var.get(),
                           round(self.severity_var.get(), 2),
                           round(self.alpha_var.get(), 2),
                           self.rt_clahe_var.get())
                    if key != matrix_key:
                        steps = self._rt_steps()
                        matrices_gpu = None
                        matrix_key = key

                t0 = time.perf_counter()
                if use_gpu:
                    # Preallocated buffers + 0..255 trick (the transform
                    # is linear, so the /255 and *255 round-trip is
                    # unnecessary).
                    if gpu_buf is None or gpu_buf[0] != frame.shape:
                        h, w = frame.shape[:2]
                        if CVD_KERNEL is not None:
                            # Kernel path: only two uint8 buffers needed
                            # (ping-pong for multi-stage modes).
                            gpu_buf = (frame.shape,
                                       cp.empty((h, w, 3), cp.uint8),
                                       None, None,
                                       cp.empty((h, w, 3), cp.uint8))
                        else:
                            gpu_buf = (frame.shape,
                                       cp.empty((h, w, 3), cp.uint8),
                                       cp.empty((h * w, 3), cp.float32),
                                       cp.empty((h * w, 3), cp.float32),
                                       cp.empty((h, w, 3), cp.uint8))
                        npix = h * w
                    _, in8, f32, o32, o8 = gpu_buf

                    if CVD_KERNEL is not None:
                        in8.set(frame)
                        src, dst = in8, o8
                        for step in steps:
                            if step[0] == 'mat':
                                # Clipping happens inside the kernel, so
                                # each stage lands back in range.
                                cvd_kernel_apply(src, dst, step[1], npix)
                                src, dst = dst, src
                            else:
                                if luts_gpu is not None:
                                    h_, w_ = frame.shape[:2]
                                    clahe_kernel_apply(src, luts_gpu,
                                                       w_, h_)
                        # Page-locked destination: a pinned copy runs at
                        # full PCIe speed, a pageable one does not.
                        if pinned_out is None or pinned_out.shape != frame.shape:
                            try:
                                mem = cp.cuda.alloc_pinned_memory(
                                    int(np.prod(frame.shape)))
                                pinned_out = np.frombuffer(
                                    mem, np.uint8,
                                    int(np.prod(frame.shape))
                                ).reshape(frame.shape)
                            except Exception:
                                pinned_out = np.empty(frame.shape, np.uint8)
                        src.get(out=pinned_out)
                        out = pinned_out
                    else:
                        if matrices_gpu is None:
                            matrices_gpu = [cp.asarray(s[1].T)
                                            for s in steps
                                            if s[0] == 'mat']
                        in8.set(frame)
                        f32[...] = in8.reshape(-1, 3)   # uint8 -> f32 cast
                        for mg in matrices_gpu:
                            cp.matmul(f32, mg, out=o32)
                            # Clip after EVERY stage: an intermediate
                            # result outside the display gamut is not
                            # what the eye would actually receive.
                            cp.clip(o32, 0, 255, out=o32)
                            f32[...] = o32
                        o8.reshape(-1, 3)[...] = f32    # f32 -> uint8 cast
                        out = cp.asnumpy(o8)
                else:
                    f = frame.astype(np.float32).reshape(-1, 3)
                    for step in steps:
                        if step[0] == 'mat':
                            f = f @ step[1].T
                            np.clip(f, 0, 255, out=f)
                        # CLAHE is GPU-only: on the CPU path it would
                        # cost more than the rest of the pipeline.
                    out = f.reshape(frame.shape).astype(np.uint8)
                proc_acc += (time.perf_counter() - t0) * 1000.0

                if self.rt_cursor_var.get() and pt is not None:
                    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                    # GetCursorPos is in VIRTUAL DESKTOP coordinates, while
                    # the frame starts at this monitor's own origin - so
                    # the offset must be subtracted, and a cursor on
                    # another monitor must not be drawn at all.
                    self._draw_cursor(out, pt.x - mon_rect[0],
                                      pt.y - mon_rect[1])

                t0 = time.perf_counter()
                cv2.imshow(win, out)
                cv2.waitKey(1)
                show_acc += (time.perf_counter() - t0) * 1000.0

                if not overlay_ready:
                    hwnd = ctypes.windll.user32.FindWindowW(None, win)
                    if hwnd:
                        overlay_hwnd = hwnd
                        ok = self._exclude_from_capture(hwnd,
                                                        click_through=True)
                        self._assert_overlay_z(hwnd)
                        msg = ("Фільтр активний." if ok else
                               "УВАГА: виключення із захоплення не "
                               "спрацювало (Windows 10 2004+).")
                        self.root.after(0, self.rt_status_var.set, msg)
                        overlay_ready = True
                elif overlay_hwnd:
                    # Keep the overlay above windows the user activates,
                    # but below the control panel.
                    self._assert_overlay_z(overlay_hwnd)

                frames += 1
                now = time.perf_counter()
                if now - t_fps >= 1.0:
                    fps = frames / (now - t_fps)
                    # Stage breakdown makes the bottleneck visible: at 4K
                    # it is usually capture + display, not the transform.
                    txt = (f"FPS {fps:.1f}   ·   {'GPU' if use_gpu else 'CPU'}"
                           f"   ·   захоплення {grab_acc / frames:.1f} мс"
                           f"   ·   обробка {proc_acc / frames:.1f} мс"
                           f"   ·   вивід {show_acc / frames:.1f} мс")
                    if self.rt_modulate_var.get():
                        txt += f"   ·   α≈{mod_alpha:.2f}"
                    self.root.after(0, self.rt_status_var.set, txt)
                    frames, t_fps = 0, now
                    proc_acc = grab_acc = show_acc = 0.0
        except Exception as e:
            import traceback
            traceback.print_exc()
            log(f"filter error: {e}")
            self.root.after(0, self.rt_status_var.set, f"Помилка: {e}")
        finally:
            self.rt_running = False
            try:
                camera.release()
            except Exception:
                try:
                    camera.stop()
                except Exception:
                    pass
            # destroyWindow only marks the window for destruction; the
            # HighGUI event loop must run afterwards or an empty
            # "CVD Screen Filter" window is left on screen.
            try:
                cv2.destroyWindow(win)
                for _ in range(5):
                    cv2.waitKey(1)
            except Exception:
                pass
            if getattr(self, 'filter_panel', None) and \
                    self.filter_panel.winfo_exists():
                self.root.after(0, lambda: self.rt_button.config(text="Старт"))
            # HighGUI can leave Tk surfaces stale after a fullscreen
            # window disappears; force a repaint of both windows.
            self.root.after(0, self._force_redraw)
            log("screen filter stopped")

    def _force_redraw(self):
        """Ask Tk to repaint everything (used after HighGUI windows go)."""
        try:
            self.root.update_idletasks()
            panel = getattr(self, 'filter_panel', None)
            if panel and panel.winfo_exists():
                panel.update_idletasks()
        except Exception:
            pass

    def _dxcam_outputs(self):
        """Enumerate capturable outputs as dxcam itself sees them:
        list of dicts {dev, out, w, h, primary}.

        Crucial on hybrid-graphics systems (iGPU + dGPU): DXGI can
        duplicate an output ONLY on the adapter that output is attached
        to, so (device_idx, output_idx) pairs must come from dxcam's own
        enumeration, not from GDI monitor indices.
        """
        import re
        outputs = []
        try:
            import dxcam
            info = dxcam.output_info()
            pat = re.compile(
                r"Device\[(\d+)\]\s*Output\[(\d+)\]:\s*"
                r"Res:\((\d+),\s*(\d+)\).*?Primary:(True|False)")
            for m in pat.finditer(info):
                outputs.append({
                    'dev': int(m.group(1)), 'out': int(m.group(2)),
                    'w': int(m.group(3)), 'h': int(m.group(4)),
                    'primary': m.group(5) == 'True'})
        except Exception as e:
            log(f"dxcam output enum failed: {e}")
        return outputs

    def _enum_monitor_rects(self):
        """Enumerate physical monitors: list of (x, y, w, h, primary).

        Done via EnumDisplayMonitors so it always reflects the CURRENT
        display configuration (dxcam caches its own enumeration at
        import time, which goes stale when monitors are un/plugged).
        """
        rects = []
        try:
            import ctypes.wintypes
            user32 = ctypes.windll.user32
            MonitorEnumProc = ctypes.WINFUNCTYPE(
                ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                ctypes.POINTER(ctypes.wintypes.RECT), ctypes.c_double)

            def cb(hmon, hdc, lprect, lparam):
                r = lprect.contents
                rects.append([r.left, r.top,
                              r.right - r.left, r.bottom - r.top,
                              r.left == 0 and r.top == 0])
                return 1

            user32.EnumDisplayMonitors(0, 0, MonitorEnumProc(cb), 0)
        except Exception as e:
            log(f"monitor enum failed: {e}")
        if not rects:
            rects = [[0, 0, 1920, 1080, True]]
        return rects

    def _refresh_monitors(self, reload_dxcam=False):
        """Refresh the monitor list; optionally re-init dxcam so its DXGI
        output enumeration matches the current display configuration."""
        if reload_dxcam:
            if getattr(self, 'rt_running', False):
                messagebox.showwarning(
                    "Увага", "Спочатку зупиніть фільтр, потім оновіть список.")
                return
            if 'dxcam' in sys.modules:
                try:
                    import importlib
                    import dxcam
                    importlib.reload(dxcam)
                    log("dxcam reloaded (display config refresh)")
                except Exception as e:
                    log(f"dxcam reload failed: {e}")

        self.rt_monitor_rects = self._enum_monitor_rects()
        self.rt_outputs = self._dxcam_outputs()

        labels = []
        if self.rt_outputs:
            for o in self.rt_outputs:
                labels.append(f"D{o['dev']}:O{o['out']}  {o['w']}×{o['h']}"
                              + (" (основний)" if o['primary'] else ""))
        else:
            # dxcam enumeration unavailable - fall back to GDI list;
            # actual (dev, out) will be brute-forced at start.
            for i, (x, y, w, h, primary) in enumerate(self.rt_monitor_rects):
                labels.append(f"{i}: {w}×{h}"
                              + (" (основний)" if primary else ""))
        self.rt_monitor_combo['values'] = labels
        if not self.rt_monitor_var.get() or \
                self.rt_monitor_var.get() not in labels:
            self.rt_monitor_combo.current(0)

    def open_cvd_test(self):
        """Launch the CVD screening test wizard."""
        CVDTestWizard(self)

    # ------------------------------------------------------------------
    # Automatic correction-gain selection
    # ------------------------------------------------------------------

    def _dominant_palette(self, image_bgr, k=8):
        """Dominant colours of the image (k-means in RGB, downsampled)."""
        small = cv2.resize(image_bgr, (128, max(1, 128 * image_bgr.shape[0]
                                                // image_bgr.shape[1])),
                           interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3)
        rgb = rgb.astype(np.float32) / 255.0
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, _, centers = cv2.kmeans(rgb, k, None, criteria, 3,
                                   cv2.KMEANS_PP_CENTERS)
        return centers  # (k, 3) RGB in [0, 1]

    def optimal_alpha(self, image, cvd_type, severity, k=8):
        """Correction gain α maximising the minimum pairwise *perceived*
        distance between the image's dominant colours.

        Rationale: daltonization remaps a 3D gamut into an (almost) 2D
        perceived space, so it can create NEW collisions (e.g. corrected
        reds landing on true blues). The min-pairwise-distance criterion
        over the actual palette balances "rescue confused pairs" against
        "don't break already-distinguishable ones". The dependence on α
        is non-monotonic, hence the grid search.

        Content-dependent by construction, which is exactly why it
        cannot be baked into a static display LUT.
        """
        palette = self._dominant_palette(image, k=k)
        m = self.get_cvd_matrix(cvd_type, severity)

        # Only pairs a normal observer actually tells apart are worth
        # preserving. Without this filter, k-means on a low-variety
        # screen returns near-duplicate centroids whose distance is ~0
        # for every alpha, and the search degenerates.
        pairs = [(i, j) for i in range(len(palette))
                 for j in range(i + 1, len(palette))
                 if np.linalg.norm(palette[i] - palette[j]) > 0.15]
        if not pairs:
            return round(float(self.alpha_var.get()), 2), 0.0

        def perceived(c):
            return np.clip(m @ np.clip(c, 0, 1), 0, 1)

        best_alpha, best_score = 1.0, -1.0
        for alpha in np.arange(0.0, 2.51, 0.1):
            d_mat = self.get_daltonization_matrix(cvd_type, severity, alpha)
            ps = [perceived(d_mat @ c) for c in palette]
            worst = min(np.linalg.norm(ps[i] - ps[j]) for i, j in pairs)
            if worst > best_score + 1e-6:
                best_score, best_alpha = worst, float(alpha)
        return round(best_alpha, 2), best_score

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
        log(f"auto-alpha: {best_alpha:.2f} (min pairwise distance "
            f"{best_score:.3f}, type={cvd_type})")
        self._set_status(f"Авто-α = {best_alpha:.2f} "
                         f"(мін. попарна розрізнюваність {best_score:.3f}). "
                         f"Обробка...")
        self.process_image()



    def get_cvd_matrix(self, cvd_type, severity):
        """Machado CVD simulation matrix M (perception model)."""
        matrices = {
            'protan': np.array([
                [0.152286, 1.052583, -0.204868],
                [0.114503, 0.786281,  0.099216],
                [-0.003882, -0.048116, 1.051998]
            ], dtype=np.float32),
            'deutan': np.array([
                [0.367322, 0.860646, -0.227968],
                [0.280085, 0.672501,  0.047413],
                [-0.011820, 0.042940, 0.968881]
            ], dtype=np.float32),
            'tritan': np.array([
                [1.255528, -0.076749, -0.178779],
                [-0.078411,  0.930809,  0.147602],
                [0.004733,  0.691367,  0.303900]
            ], dtype=np.float32)
        }

        identity   = np.eye(3, dtype=np.float32)
        cvd_matrix = matrices[cvd_type]
        return identity + severity * (cvd_matrix - identity)

    def get_error_shift_matrix(self, cvd_type):
        """Fidaner-style error redistribution matrix S.

        The error (information lost to the CVD observer) is shifted into
        colour channels the observer can still perceive:
          - protan / deutan: red-green error -> blue + remaining channel
          - tritan:          blue-yellow error -> red + green
        """
        if cvd_type in ('protan', 'deutan'):
            return np.array([
                [0.0, 0.0, 0.0],
                [0.7, 1.0, 0.0],
                [0.7, 0.0, 1.0]
            ], dtype=np.float32)
        else:  # tritan
            return np.array([
                [1.0, 0.0, 0.7],
                [0.0, 1.0, 0.7],
                [0.0, 0.0, 0.0]
            ], dtype=np.float32)

    def get_daltonization_matrix(self, cvd_type, severity, alpha=1.0):
        """Effective daltonization matrix D(α) = I + α·S @ (I - M).

        Daltonization is a linear operator, so the full pipeline
        (simulate -> error -> redistribute -> add back) collapses into a
        single 3x3 matrix with the same computational cost as simulation.

        alpha is the correction gain: how aggressively the lost
        information is redistributed. alpha > 1 improves discriminability
        for the CVD observer at the cost of stronger colour distortion
        and gamut clipping (classic daltonization trade-off; a candidate
        for per-user calibration).
        """
        m = self.get_cvd_matrix(cvd_type, severity)
        identity = np.eye(3, dtype=np.float32)
        s = self.get_error_shift_matrix(cvd_type)
        return identity + alpha * (s @ (identity - m))

    # ------------------------------------------------------------------
    # Processing methods (identical pipelines, matrix passed in)
    # ------------------------------------------------------------------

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
            p = self._P_BGR
            m_bgr = (p @ cvd_matrix @ p).astype(np.float32)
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
    """Adaptive CVD screening test (CCT-style).

    For each confusion axis (protan / deutan / tritan) an adaptive
    staircase finds the chromatic offset threshold: 4 dot-patches are
    shown, one is tinted along the tested confusion line by offset s;
    a correct pick decreases s, a miss increases it. Every dot gets
    random luminance jitter, so the target can be identified only by
    chromaticity (the Ishihara principle).

    The axis with the highest threshold gives the CVD type; the
    threshold magnitude maps to the Machado severity parameter.

    This is a SCREENING procedure on an uncalibrated monitor, not a
    medical diagnosis - stated to the user on the intro screen.
    """

    AXES = ['protan', 'deutan', 'tritan']
    UA_AXIS = {'protan': 'протан', 'deutan': 'дейтан', 'tritan': 'тритан'}
    BASE = np.array([0.55, 0.55, 0.55], dtype=np.float32)

    S_START, S_MIN, S_MAX = 0.35, 0.02, 0.45
    STEP_DOWN, STEP_UP = 0.65, 1.8      # ~70%-correct staircase
    MAX_TRIALS, MAX_REVERSALS = 12, 5
    T_NORM, T_SEV1 = 0.05, 0.35         # threshold -> severity mapping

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

        self.rng = np.random.default_rng()
        self.axis_idx = 0
        self.trial = 0
        self.s = self.S_START
        self.reversals = []
        self.last_correct = None
        self.history = []                # s values of current axis
        self.thresholds = {}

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
    def _confusion_dir(self, axis):
        m = self.app.get_cvd_matrix(axis, 1.0)
        _, _, vt = np.linalg.svd(m)
        return vt[-1].astype(np.float32)

    def _start_axis(self):
        self.s = self.S_START
        self.trial = 0
        self.reversals = []
        self.last_correct = None
        self.history = []
        self._build_trial_ui()
        self._next_trial()

    def _next_trial(self):
        self.trial += 1
        axis = self.AXES[self.axis_idx]
        self.progress_var.set(
            f"Серія {self.axis_idx + 1}/3 ({self.UA_AXIS[axis]})   "
            f"спроба {self.trial}/{self.MAX_TRIALS}")

        n = self._confusion_dir(axis)
        sign = 1 if self.rng.random() < 0.5 else -1
        target_col = np.clip(self.BASE + sign * self.s * n, 0, 1)
        self.target_patch = int(self.rng.integers(0, 4))
        self.history.append(self.s)

        self.canvas.delete("all")
        # 2x2 grid of dot patches
        pw, ph, gap = (self.cw - 20 - 16) // 2, (self.ch - 20 - 16) // 2, 16
        for p in range(4):
            px = 10 + (p % 2) * (pw + gap)
            py = 10 + (p // 2) * (ph + gap)
            col = target_col if p == self.target_patch else self.BASE
            for _ in range(130):
                r = self.rng.integers(4, 10)
                x = self.rng.integers(px + r, px + pw - r)
                y = self.rng.integers(py + r, py + ph - r)
                # multiplicative luminance jitter: brightness is useless
                # as a cue, only chromaticity identifies the target
                lum = 1.0 + self.rng.uniform(-0.28, 0.28)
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
        correct = (picked == self.target_patch)

        # staircase update
        if self.last_correct is not None and correct != self.last_correct:
            self.reversals.append(self.s)
        self.last_correct = correct
        self.s = (self.s * self.STEP_DOWN if correct
                  else self.s * self.STEP_UP)
        self.s = float(np.clip(self.s, self.S_MIN, self.S_MAX))

        if (len(self.reversals) >= self.MAX_REVERSALS
                or self.trial >= self.MAX_TRIALS):
            self._finish_axis()
        else:
            self._next_trial()

    def _finish_axis(self):
        # threshold: geometric mean of reversal points (fallback: last s)
        vals = self.reversals[-4:] if len(self.reversals) >= 2 \
            else self.history[-3:]
        threshold = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-4)))))
        axis = self.AXES[self.axis_idx]
        self.thresholds[axis] = threshold
        log(f"cvd test: axis={axis} threshold={threshold:.3f} "
            f"trials={self.trial} reversals={len(self.reversals)}")

        self.axis_idx += 1
        if self.axis_idx < len(self.AXES):
            self._start_axis()
        else:
            self._show_results()

    # -------------------------------------------------- results
    def _severity(self, threshold):
        return float(np.clip((threshold - self.T_NORM)
                             / (self.T_SEV1 - self.T_NORM), 0, 1))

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

        severities = {a: self._severity(t) for a, t in self.thresholds.items()}
        best_axis = max(severities, key=severities.get)
        best_sev = severities[best_axis]

        rows = "\n".join(
            f"   {UA_CVD[a]:14s}  поріг {self.thresholds[a]:.3f}   "
            f"ступінь {severities[a]:.2f}"
            for a in self.AXES)

        if best_sev < 0.15:
            verdict = ("Суттєвих порушень колірного сприйняття не виявлено.\n"
                       "Корекція не потрібна (ступінь 0).")
            self.rec = (best_axis, 0.0, 1.0)
        else:
            alpha = 0.8 if best_sev < 0.35 else (1.0 if best_sev < 0.7 else 1.2)
            verdict = (f"Найімовірніший тип: {UA_CVD[best_axis]} "
                       f"(ступінь ≈ {best_sev:.2f}).\n"
                       f"Рекомендовані параметри: тип {best_axis}, "
                       f"ступінь {best_sev:.2f}, α {alpha:.1f}\n"
                       f"(для конкретного зображення уточнюйте через Авто-α).")
            self.rec = (best_axis, round(best_sev, 2), alpha)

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
        self.axis_idx = 0
        self.thresholds = {}
        self._build_intro()


def main():
    # Per-monitor DPI awareness: without it Windows bitmap-stretches the
    # whole window at 125-150% scaling, which blurs it and makes the
    # layout overflow. With it we get real pixels and scale tk manually.
    scaling = 1.0
    if sys.platform == 'win32':
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
            dpi = ctypes.windll.user32.GetDpiForSystem()
            scaling = dpi / 96.0
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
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