"""CVD colour-adaptation engine, independent of any GUI toolkit.

Everything that defines the *method* lives here: the Machado perception
model, the Fidaner error-shift, the daltonization operator D(alpha), the
CUDA kernels, the content-adaptive gain search, the real-time screen
filter loop and the adaptive screening staircase.

The comparison workbench (Tkinter) and the tray application (Qt) are two
front-ends over this single module, so both drive numerically identical
transforms.

  Simulation:    M(s) = I + s*(M1 - I)
  Daltonization: D(a) = I + a*S*(I - M)
  Verification:  clip(M * clip(D * x))   -- two stages, never M*D
"""

import ctypes
import json
import os
import re
import sys
import threading
import time

import cv2
import numpy as np


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")


# ---------------------------------------------------------------------------
# Capture/compute adapter binding
# ---------------------------------------------------------------------------
def _pin_capture_adapter():
    """Bind the process to the adapter that drives the display.

    Loading the CUDA runtime first moves the process onto the discrete
    GPU, and DXGI Desktop Duplication then fails with
    DXGI_ERROR_UNSUPPORTED (0x887A0004) for a display attached to the
    integrated one - the usual hybrid-laptop layout. Creating and
    immediately releasing a duplication interface before CUDA is loaded
    settles the binding for the lifetime of the process, after which
    capture and CUDA coexist.
    """
    if sys.platform != 'win32':
        return
    try:
        import dxcam
        cam = dxcam.create(output_color="BGR")
        if cam is not None:
            cam.release()
            log("capture adapter pinned before CUDA init")
    except Exception as e:
        log(f"capture warm-up skipped: {e}")


_pin_capture_adapter()

# ---------------------------------------------------------------------------
# GPU availability
# ---------------------------------------------------------------------------
CUPY_AVAILABLE = False
GPU_MESSAGE = ""
cp = None
try:
    import cupy as cp  # noqa: F811
    # The first allocation is what actually loads the CUDA runtime, so a
    # broken installation surfaces here rather than mid-stream.
    _t = cp.random.random((512, 512), dtype=cp.float32)
    _ = cp.asnumpy(cp.matmul(_t, _t))
    cp.cuda.Stream.null.synchronize()
    CUPY_AVAILABLE = True
    GPU_MESSAGE = "GPU готовий"
except ImportError as e:
    GPU_MESSAGE = ("CuPy встановлено, але CUDA не завантажується"
                   if cp is not None else "CuPy не встановлено — режим CPU")
    log(f"gpu unavailable: {e}")
except Exception as e:
    GPU_MESSAGE = f"GPU недоступний ({type(e).__name__}) — режим CPU"
    log(f"gpu init failed: {type(e).__name__}: {e}")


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

# The costly part of real-time CLAHE at 4K is the per-pixel application,
# not the statistics: the 8x8 LUT grid is built on a 1/8-scale luminance
# copy on the CPU (~4 ms, correlation 0.999 vs cv2.createCLAHE) and only
# the bilinear lookup runs per pixel here.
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

CVD_KERNEL = None
CLAHE_KERNEL = None

if CUPY_AVAILABLE:
    try:
        CVD_KERNEL = cp.RawKernel(_CVD_KERNEL_SRC, 'cvd_transform')
        _src = cp.zeros((4, 3), cp.uint8)
        _dst = cp.empty((4, 3), cp.uint8)
        CVD_KERNEL((1,), (4,), (_src, _dst,
                                cp.asarray(np.eye(3, dtype=np.float32).ravel()),
                                4))
        cp.cuda.Stream.null.synchronize()
        log("cuda kernel compiled")
    except Exception as e:
        CVD_KERNEL = None
        log(f"cuda kernel unavailable: {type(e).__name__}")
    try:
        CLAHE_KERNEL = cp.RawKernel(_CLAHE_KERNEL_SRC, 'clahe_apply')
        CLAHE_KERNEL((1,), (4,), (cp.zeros((2, 2, 3), cp.uint8),
                                  cp.asarray(np.tile(
                                      np.arange(256, dtype=np.float32), 64)),
                                  2, 2, 8, 8, 4))
        cp.cuda.Stream.null.synchronize()
        log("clahe kernel compiled")
    except Exception as e:
        CLAHE_KERNEL = None
        log(f"clahe kernel unavailable: {type(e).__name__}")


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


def clahe_kernel_apply(img_gpu, luts_gpu, w, h, gx=8, gy=8):
    n = w * h
    threads = 256
    CLAHE_KERNEL(((n + threads - 1) // threads,), (threads,),
                 (img_gpu, luts_gpu, w, h, gx, gy, n))


def cvd_kernel_apply(src_gpu, dst_gpu, matrix_bgr, n_pixels):
    m_flat = cp.asarray(np.ascontiguousarray(matrix_bgr, dtype=np.float32)
                        .ravel())
    threads = 256
    CVD_KERNEL(((n_pixels + threads - 1) // threads,), (threads,),
               (src_gpu, dst_gpu, m_flat, n_pixels))


# ---------------------------------------------------------------------------
# Colour model
# ---------------------------------------------------------------------------
CVD_TYPES = ('protan', 'deutan', 'tritan')
UA_CVD = {'protan': 'протанопія', 'deutan': 'дейтеранопія',
          'tritan': 'тританопія'}
UA_CVD_SHORT = {'protan': 'протан', 'deutan': 'дейтан', 'tritan': 'тритан'}
MODES = ('Дальтонізація', 'Симуляція', 'Верифікація')

_MACHADO = {
    'protan': np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]], dtype=np.float32),
    'deutan': np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]], dtype=np.float32),
    'tritan': np.array([[1.255528, -0.076749, -0.178779],
                        [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]], dtype=np.float32),
}

# BGR<->RGB permutation: pre-permuting the matrix removes the per-frame
# cvtColor call entirely.
P_BGR = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)


def to_bgr(matrix):
    return (P_BGR @ matrix @ P_BGR).astype(np.float32)


def get_cvd_matrix(cvd_type, severity):
    """Machado simulation matrix M(s) = I + s*(M1 - I)."""
    identity = np.eye(3, dtype=np.float32)
    return identity + float(severity) * (_MACHADO[cvd_type] - identity)


def get_error_shift_matrix(cvd_type):
    """Fidaner error redistribution matrix S.

    protan/deutan: red-green error -> blue + remaining channel;
    tritan: blue-yellow error -> red + green.
    """
    if cvd_type in ('protan', 'deutan'):
        return np.array([[0.0, 0.0, 0.0],
                         [0.7, 1.0, 0.0],
                         [0.7, 0.0, 1.0]], dtype=np.float32)
    return np.array([[1.0, 0.0, 0.7],
                     [0.0, 1.0, 0.7],
                     [0.0, 0.0, 0.0]], dtype=np.float32)


def get_daltonization_matrix(cvd_type, severity, alpha=1.0):
    """D(alpha) = I + alpha*S*(I - M).

    The whole correction pipeline is linear, so it collapses into one 3x3
    matrix costing exactly as much as simulation.
    """
    identity = np.eye(3, dtype=np.float32)
    m = get_cvd_matrix(cvd_type, severity)
    s = get_error_shift_matrix(cvd_type)
    return identity + float(alpha) * (s @ (identity - m))


def confusion_direction(cvd_type):
    """Direction in RGB the observer is (near) blind to.

    Smallest singular vector of the full-severity simulation matrix: the
    axis along which the screening stimulus is displaced.
    """
    _, _, vt = np.linalg.svd(get_cvd_matrix(cvd_type, 1.0))
    return vt[-1].astype(np.float32)


def dominant_palette(image_bgr, k=8):
    """Dominant colours (k-means in RGB on a downsampled copy)."""
    h = max(1, 128 * image_bgr.shape[0] // image_bgr.shape[1])
    small = cv2.resize(image_bgr, (128, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    rgb = rgb.astype(np.float32) / 255.0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(rgb, k, None, criteria, 3,
                               cv2.KMEANS_PP_CENTERS)
    return centers


def optimal_alpha(image_bgr, cvd_type, severity, k=8, fallback=1.0):
    """Gain maximising the minimum pairwise *perceived* distance.

    Daltonization remaps a 3D gamut into an almost 2D perceived space, so
    it can create NEW collisions; the dependence on alpha is therefore
    non-monotonic and needs a grid search rather than a formula.
    """
    palette = dominant_palette(image_bgr, k=k)
    m = get_cvd_matrix(cvd_type, severity)

    # Only pairs a normal observer tells apart are worth preserving:
    # without this filter, k-means on a low-variety screen returns
    # near-duplicate centroids and the criterion degenerates.
    pairs = [(i, j) for i in range(len(palette))
             for j in range(i + 1, len(palette))
             if np.linalg.norm(palette[i] - palette[j]) > 0.15]
    if not pairs:
        return round(float(fallback), 2), 0.0

    def perceived(c):
        return np.clip(m @ np.clip(c, 0, 1), 0, 1)

    best_alpha, best_score = 1.0, -1.0
    for alpha in np.arange(0.0, 2.51, 0.1):
        d = get_daltonization_matrix(cvd_type, severity, alpha)
        ps = [perceived(d @ c) for c in palette]
        worst = min(np.linalg.norm(ps[i] - ps[j]) for i, j in pairs)
        if worst > best_score + 1e-6:
            best_score, best_alpha = worst, float(alpha)
    return round(best_alpha, 2), best_score


# ---------------------------------------------------------------------------
# Persistent settings (shared with the comparison workbench)
# ---------------------------------------------------------------------------
PREF_PATH = os.path.join(os.path.expanduser("~"), ".cvd_app_prefs.json")

_DEFAULTS = {
    'cvd_type': 'protan',
    'severity': 1.0,
    'alpha': 1.0,
    'mode': 'Дальтонізація',
    'clahe': False,
    'auto_alpha': False,
    'modulate': False,
    'mod_amp': 0.5,
    'mod_freq': 2.0,
    'mod_wave': 'Синус',
    'cursor': True,
    'monitor_idx': 0,
    'theme': 'day',
    'setup_done': False,
    'start_filter_on_launch': False,
}


class Settings:
    """Flat key/value store backed by ~/.cvd_app_prefs.json."""

    def __init__(self):
        self._data = dict(_DEFAULTS)
        self.load()

    def load(self):
        try:
            with open(PREF_PATH, 'r', encoding='utf-8') as f:
                stored = json.load(f)
            for k, v in stored.items():
                self._data[k] = v
        except Exception:
            pass

    def save(self):
        try:
            data = {}
            if os.path.exists(PREF_PATH):
                with open(PREF_PATH, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            data.update(self._data)
            with open(PREF_PATH, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
        except Exception as e:
            log(f"pref save failed: {e}")

    def __getattr__(self, name):
        try:
            return self.__dict__['_data'][name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        if name.startswith('_'):
            super().__setattr__(name, value)
        else:
            self._data[name] = value


# ---------------------------------------------------------------------------
# Display enumeration
# ---------------------------------------------------------------------------
def enum_monitor_rects():
    """Physical monitors as (x, y, w, h, primary) via EnumDisplayMonitors.

    Always reflects the CURRENT configuration; dxcam caches its own
    enumeration at import time and goes stale when monitors are moved.
    """
    rects = []
    try:
        import ctypes.wintypes
        user32 = ctypes.windll.user32
        proc = ctypes.WINFUNCTYPE(
            ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
            ctypes.POINTER(ctypes.wintypes.RECT), ctypes.c_double)

        def cb(hmon, hdc, lprect, lparam):
            r = lprect.contents
            rects.append([r.left, r.top, r.right - r.left, r.bottom - r.top,
                          r.left == 0 and r.top == 0])
            return 1

        user32.EnumDisplayMonitors(0, 0, proc(cb), 0)
    except Exception as e:
        log(f"monitor enum failed: {e}")
    return rects or [[0, 0, 1920, 1080, True]]


def dxcam_outputs():
    """Capturable outputs as dxcam sees them: {dev, out, w, h, primary}.

    On hybrid graphics DXGI can duplicate an output only on the adapter
    it is attached to, so the (device, output) pairs must come from
    dxcam's own enumeration rather than from GDI indices.
    """
    outputs = []
    try:
        import dxcam
        pat = re.compile(r"Device\[(\d+)\]\s*Output\[(\d+)\]:\s*"
                         r"Res:\((\d+),\s*(\d+)\).*?Primary:(True|False)")
        for m in pat.finditer(dxcam.output_info()):
            outputs.append({'dev': int(m.group(1)), 'out': int(m.group(2)),
                            'w': int(m.group(3)), 'h': int(m.group(4)),
                            'primary': m.group(5) == 'True'})
    except Exception as e:
        log(f"dxcam output enum failed: {e}")
    return outputs


def monitor_labels():
    outs = dxcam_outputs()
    if outs:
        return [f"D{o['dev']}:O{o['out']}  {o['w']}×{o['h']}"
                + (" (основний)" if o['primary'] else "") for o in outs]
    return [f"{i}: {r[2]}×{r[3]}" + (" (основний)" if r[4] else "")
            for i, r in enumerate(enum_monitor_rects())]


# ---------------------------------------------------------------------------
# Real-time screen filter
# ---------------------------------------------------------------------------
_GWL_EXSTYLE = -20
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_HWND_TOPMOST = -1
_SWP_NOMOVE, _SWP_NOSIZE, _SWP_NOACTIVATE = 0x0002, 0x0001, 0x0010


def assert_topmost(hwnd):
    """Re-assert HWND_TOPMOST without activating the window."""
    ctypes.windll.user32.SetWindowPos(
        hwnd, _HWND_TOPMOST, 0, 0, 0, 0,
        _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE)


def exclude_from_capture(hwnd, click_through=False):
    """Topmost + excluded from screen capture (+ optional click-through).

    Without the exclusion the filter captures its own output and the
    feedback loop saturates the screen within a few frames.
    """
    user32 = ctypes.windll.user32
    ex = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
    ex |= _WS_EX_LAYERED | _WS_EX_TOOLWINDOW
    if click_through:
        ex |= _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE
    user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, ex)
    assert_topmost(hwnd)
    return bool(user32.SetWindowDisplayAffinity(hwnd,
                                                _WDA_EXCLUDEFROMCAPTURE))


class ScreenFilter:
    """DXGI capture -> CUDA transform -> fullscreen click-through overlay.

    Runs in its own thread; every cv2 HighGUI call stays inside it.
    Callbacks are invoked from that thread, so a GUI front-end must
    marshal them onto its own loop.
    """

    WINDOW = "CVD Screen Filter"

    def __init__(self, settings, on_status=None, on_stopped=None,
                 on_alpha=None):
        self.settings = settings
        self.on_status = on_status or (lambda msg: None)
        self.on_stopped = on_stopped or (lambda: None)
        self.on_alpha = on_alpha or (lambda a: None)
        self.running = False
        self._thread = None
        # Front-end window that must stay ABOVE the overlay: it is itself
        # excluded from capture, so if the overlay covered it the window
        # would simply vanish for the user.
        self.panel_hwnd = None

    # -- public API ----------------------------------------------------
    def start(self):
        if self.running:
            return
        if sys.platform != 'win32':
            self.on_status("Фільтр екрана працює лише у Windows.")
            return
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False

    def toggle(self):
        self.stop() if self.running else self.start()

    # -- pipeline construction ----------------------------------------
    def _steps(self):
        """Ordered pipeline for the current mode: ('mat', M) or ('clahe',).

        Verification keeps TWO matrices instead of the product M*D,
        because the intermediate must be clipped to the display gamut:
        about 8% of channels fall outside [0,255] after daltonization.
        """
        s = self.settings
        m = get_cvd_matrix(s.cvd_type, s.severity)
        if s.mode == "Симуляція":
            return [('mat', to_bgr(m))]

        d = get_daltonization_matrix(s.cvd_type, s.severity, s.alpha)
        steps = [('mat', to_bgr(d))]
        if s.clahe and CLAHE_KERNEL is not None and CVD_KERNEL is not None:
            steps.append(('clahe',))
        if s.mode == "Верифікація":
            steps.append(('mat', to_bgr(m)))
        return steps

    def _modulated_alpha(self, t):
        """Time-varying gain: colours with a large error term shimmer.

        A dichromat loses a chromatic dimension but keeps normal temporal
        sensitivity, so varying alpha moves each colour proportionally to
        S(I-M)x -- confusable regions acquire temporal contrast while
        correctly perceived ones stay still. Frequency is capped at 4 Hz,
        well below the photosensitivity band.
        """
        s = self.settings
        phase = (t * float(s.mod_freq)) % 1.0
        if s.mod_wave == "Синус":
            osc = np.sin(2 * np.pi * phase)
        elif s.mod_wave == "Трикутник":
            osc = 4 * abs(phase - 0.5) - 1
        else:
            osc = 1.0 if phase < 0.5 else -1.0
        return float(np.clip(s.alpha + float(s.mod_amp) * osc, 0.0, 2.5))

    def _modulated_matrix(self, alpha):
        s = self.settings
        m = get_cvd_matrix(s.cvd_type, s.severity)
        if s.mode == "Симуляція":
            eff = m
        else:
            d = get_daltonization_matrix(s.cvd_type, s.severity, alpha)
            eff = d if s.mode == "Дальтонізація" else m @ d
        return to_bgr(eff)

    def _assert_overlay_z(self, overlay_hwnd):
        """Keep the overlay topmost but directly below the control panel."""
        user32 = ctypes.windll.user32
        if self.panel_hwnd and user32.IsWindow(self.panel_hwnd):
            user32.SetWindowPos(overlay_hwnd, self.panel_hwnd, 0, 0, 0, 0,
                                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE)
        else:
            assert_topmost(overlay_hwnd)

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

    def _create_camera(self):
        """Chosen output first, then every (device, output) pair.

        Brute force is required on hybrid iGPU+dGPU systems, where
        duplication works only on the adapter driving the output; the
        others raise DXGI_ERROR_UNSUPPORTED (0x887A0004).
        """
        import dxcam
        outputs = dxcam_outputs()
        idx = max(0, int(self.settings.monitor_idx))
        cand = []
        if outputs and idx < len(outputs):
            cand.append((outputs[idx]['dev'], outputs[idx]['out']))
        cand += [(o['dev'], o['out']) for o in outputs]
        cand += [(d, o) for d in range(3) for o in range(3)]

        seen = set()
        for dev, out in cand:
            if (dev, out) in seen:
                continue
            seen.add((dev, out))
            try:
                cam = dxcam.create(device_idx=dev, output_idx=out,
                                   output_color="BGR")
            except Exception as e:
                log(f"dxcam.create failed (dev={dev}, out={out}): {e}")
                continue
            if cam is not None:
                log(f"dxcam.create OK: device={dev} output={out}")
                return cam, dev, out
        return None, None, None

    # -- main loop -----------------------------------------------------
    def _loop(self):
        try:
            import dxcam  # noqa: F401
        except ImportError:
            self.running = False
            self.on_status("Встановіть dxcam: pip install dxcam")
            self.on_stopped()
            return

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

        camera, dev, out = self._create_camera()
        if camera is None:
            # Stale DXGI enumeration (monitor un/plugged): reload & retry.
            try:
                import importlib
                import dxcam
                importlib.reload(dxcam)
                camera, dev, out = self._create_camera()
            except Exception as e:
                log(f"dxcam reload failed: {e}")
        if camera is None:
            self.running = False
            self.on_status("Не вдалося захопити екран на жодному адаптері.")
            self.on_stopped()
            return

        rects = enum_monitor_rects()
        mon_rect = rects[0]
        matched = [r for r in rects
                   if r[2] == camera.width and r[3] == camera.height]
        if len(matched) == 1:
            mon_rect = matched[0]
        elif matched:
            prim = [r for r in matched if r[4]]
            mon_rect = prim[0] if prim else matched[0]

        use_gpu = CUPY_AVAILABLE
        win = self.WINDOW
        # cv2.WINDOW_OPENGL is deliberately NOT used: its GL context
        # leaves other toolkits' widgets unpainted on Windows.
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.moveWindow(win, mon_rect[0] + 10, mon_rect[1] + 10)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

        gpu_buf = npix = None
        overlay_hwnd = None
        matrix_key = steps = matrices_gpu = None
        luts_gpu, t_luts, auto_thumb = None, 0.0, None
        pinned_out, last_frame = None, None
        t_auto = 0.0
        t_mod_start = time.perf_counter()
        mod_alpha = self.settings.alpha
        frames, t_fps = 0, time.perf_counter()
        proc_acc = grab_acc = show_acc = 0.0
        try:
            import ctypes.wintypes as wt
            pt = wt.POINT()
        except Exception:
            pt = None

        log(f"screen filter started (device={dev} output={out}, "
            f"{camera.width}x{camera.height})")
        self.on_status(f"Захоплення: адаптер {dev}, вихід {out}, "
                       f"{camera.width}×{camera.height}")
        try:
            while self.running:
                s = self.settings
                t_grab = time.perf_counter()
                # Non-blocking: grab() returns None when the screen has
                # not changed and never hangs if capture silently dies.
                frame = camera.grab()
                grab_acc += (time.perf_counter() - t_grab) * 1000.0
                if frame is None:
                    # Modulation must keep animating on a static screen.
                    if s.modulate and last_frame is not None:
                        frame = last_frame
                    else:
                        cv2.waitKey(1)
                        if overlay_hwnd:
                            self._assert_overlay_z(overlay_hwnd)
                        time.sleep(0.004)
                        continue
                else:
                    last_frame = frame

                if (s.auto_alpha and not s.modulate
                        and time.perf_counter() - t_auto > 1.0):
                    t_auto = time.perf_counter()
                    # Skip unchanged screens: otherwise the gain keeps
                    # drifting and the colours visibly crawl.
                    thumb = frame[::32, ::32].astype(np.int16)
                    if (auto_thumb is None or thumb.shape != auto_thumb.shape
                            or np.abs(thumb - auto_thumb).mean() > 2.0):
                        auto_thumb = thumb
                        try:
                            a_new, _ = optimal_alpha(frame, s.cvd_type,
                                                     s.severity, k=6,
                                                     fallback=s.alpha)
                            # Dead zone: small differences are ignored so
                            # the gain settles instead of oscillating.
                            if abs(a_new - s.alpha) > 0.15:
                                s.alpha = round(
                                    s.alpha + 0.5 * (a_new - s.alpha), 2)
                                self.on_alpha(s.alpha)
                        except Exception as e:
                            log(f"auto-alpha (screen) failed: {e}")

                if (s.clahe and CLAHE_KERNEL is not None and use_gpu
                        and CVD_KERNEL is not None
                        and time.perf_counter() - t_luts > 0.2):
                    t_luts = time.perf_counter()
                    try:
                        luts_gpu = cp.asarray(clahe_luts(frame).ravel())
                    except Exception as e:
                        log(f"clahe luts failed: {e}")
                        luts_gpu = None

                if s.modulate:
                    mod_alpha = self._modulated_alpha(
                        time.perf_counter() - t_mod_start)
                    steps = [('mat', self._modulated_matrix(mod_alpha))]
                    matrices_gpu, matrix_key = None, None
                else:
                    key = (s.mode, s.cvd_type, round(float(s.severity), 2),
                           round(float(s.alpha), 2), bool(s.clahe))
                    if key != matrix_key:
                        steps = self._steps()
                        matrices_gpu, matrix_key = None, key

                t0 = time.perf_counter()
                if use_gpu:
                    if gpu_buf is None or gpu_buf[0] != frame.shape:
                        h, w = frame.shape[:2]
                        if CVD_KERNEL is not None:
                            gpu_buf = (frame.shape, cp.empty((h, w, 3), cp.uint8),
                                       None, None, cp.empty((h, w, 3), cp.uint8))
                        else:
                            gpu_buf = (frame.shape, cp.empty((h, w, 3), cp.uint8),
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
                                # every stage lands back in range.
                                cvd_kernel_apply(src, dst, step[1], npix)
                                src, dst = dst, src
                            elif luts_gpu is not None:
                                h_, w_ = frame.shape[:2]
                                clahe_kernel_apply(src, luts_gpu, w_, h_)
                        # Page-locked destination: a pinned copy runs at
                        # full PCIe speed, a pageable one does not.
                        if pinned_out is None or pinned_out.shape != frame.shape:
                            try:
                                nbytes = int(np.prod(frame.shape))
                                mem = cp.cuda.alloc_pinned_memory(nbytes)
                                pinned_out = np.frombuffer(
                                    mem, np.uint8, nbytes).reshape(frame.shape)
                            except Exception:
                                pinned_out = np.empty(frame.shape, np.uint8)
                        src.get(out=pinned_out)
                        out_img = pinned_out
                    else:
                        if matrices_gpu is None:
                            matrices_gpu = [cp.asarray(st[1].T) for st in steps
                                            if st[0] == 'mat']
                        in8.set(frame)
                        f32[...] = in8.reshape(-1, 3)
                        for mg in matrices_gpu:
                            cp.matmul(f32, mg, out=o32)
                            cp.clip(o32, 0, 255, out=o32)
                            f32[...] = o32
                        o8.reshape(-1, 3)[...] = f32
                        out_img = cp.asnumpy(o8)
                else:
                    f = frame.astype(np.float32).reshape(-1, 3)
                    for step in steps:
                        if step[0] == 'mat':
                            f = f @ step[1].T
                            np.clip(f, 0, 255, out=f)
                    out_img = f.reshape(frame.shape).astype(np.uint8)
                proc_acc += (time.perf_counter() - t0) * 1000.0

                if s.cursor and pt is not None:
                    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                    # GetCursorPos is in virtual-desktop coordinates while
                    # the frame starts at this monitor's own origin.
                    self._draw_cursor(out_img, pt.x - mon_rect[0],
                                      pt.y - mon_rect[1])

                t0 = time.perf_counter()
                cv2.imshow(win, out_img)
                cv2.waitKey(1)
                show_acc += (time.perf_counter() - t0) * 1000.0

                if overlay_hwnd is None:
                    hwnd = ctypes.windll.user32.FindWindowW(None, win)
                    if hwnd:
                        overlay_hwnd = hwnd
                        ok = exclude_from_capture(hwnd, click_through=True)
                        self._assert_overlay_z(hwnd)
                        if not ok:
                            self.on_status("УВАГА: виключення із захоплення "
                                           "не спрацювало (потрібна "
                                           "Windows 10 2004+).")
                else:
                    # Activation changes push the overlay down the
                    # z-order, so it is re-asserted every frame.
                    self._assert_overlay_z(overlay_hwnd)

                frames += 1
                now = time.perf_counter()
                if now - t_fps >= 1.0:
                    fps = frames / (now - t_fps)
                    txt = (f"FPS {fps:.1f} · {'GPU' if use_gpu else 'CPU'} · "
                           f"захоплення {grab_acc / frames:.1f} мс · "
                           f"обробка {proc_acc / frames:.1f} мс · "
                           f"вивід {show_acc / frames:.1f} мс")
                    if s.modulate:
                        txt += f" · α≈{mod_alpha:.2f}"
                    self.on_status(txt)
                    frames, t_fps = 0, now
                    proc_acc = grab_acc = show_acc = 0.0
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.on_status(f"Помилка фільтра: {e}")
        finally:
            self.running = False
            try:
                camera.release()
            except Exception:
                try:
                    camera.stop()
                except Exception:
                    pass
            # destroyWindow only marks the window for destruction; the
            # HighGUI loop must run afterwards or an empty window stays.
            try:
                cv2.destroyWindow(win)
                for _ in range(5):
                    cv2.waitKey(1)
            except Exception:
                pass
            log("screen filter stopped")
            self.on_stopped()


# ---------------------------------------------------------------------------
# Adaptive screening staircase
# ---------------------------------------------------------------------------
class CVDStaircase:
    """Adaptive CVD screening procedure (Cambridge Colour Test style).

    For each confusion axis a staircase finds the chromatic offset
    threshold: four dot patches are shown, one displaced along the tested
    confusion line by s. A correct pick lowers s, a miss raises it. Dot
    luminance is jittered, so only chromaticity identifies the target.

    Screening on an uncalibrated monitor, not a medical diagnosis.
    """

    AXES = CVD_TYPES
    BASE = np.array([0.55, 0.55, 0.55], dtype=np.float32)
    S_START, S_MIN, S_MAX = 0.35, 0.02, 0.45
    STEP_DOWN, STEP_UP = 0.65, 1.8          # ~70%-correct staircase
    MAX_TRIALS, MAX_REVERSALS = 12, 5
    T_NORM, T_SEV1 = 0.05, 0.35             # threshold -> severity mapping
    LUM_JITTER = 0.28
    DOTS_PER_PATCH = 130

    def __init__(self, rng=None):
        self.rng = rng or np.random.default_rng()
        self.thresholds = {}
        self.reset()

    def reset(self):
        self.thresholds = {}
        self.axis_idx = 0
        self._start_axis()

    def _start_axis(self):
        self.s = self.S_START
        self.trial = 0
        self.reversals = []
        self.history = []
        self.last_correct = None
        self.target_patch = 0

    @property
    def axis(self):
        return self.AXES[self.axis_idx]

    def next_trial(self):
        """Colours for the next trial; target_patch is the odd one out."""
        self.trial += 1
        n = confusion_direction(self.axis)
        sign = 1 if self.rng.random() < 0.5 else -1
        target = np.clip(self.BASE + sign * self.s * n, 0, 1)
        self.target_patch = int(self.rng.integers(0, 4))
        self.history.append(self.s)
        return {'base': self.BASE, 'target': target.astype(np.float32),
                'target_patch': self.target_patch, 'axis': self.axis,
                'trial': self.trial, 'axis_idx': self.axis_idx}

    def answer(self, picked):
        """Register a response; returns 'next', 'axis_done' or 'done'."""
        correct = (picked == self.target_patch)
        if self.last_correct is not None and correct != self.last_correct:
            self.reversals.append(self.s)
        self.last_correct = correct
        self.s = self.s * (self.STEP_DOWN if correct else self.STEP_UP)
        self.s = float(np.clip(self.s, self.S_MIN, self.S_MAX))

        if (len(self.reversals) >= self.MAX_REVERSALS
                or self.trial >= self.MAX_TRIALS):
            self._finish_axis()
            return 'done' if self.axis_idx >= len(self.AXES) else 'axis_done'
        return 'next'

    def _finish_axis(self):
        # Threshold: geometric mean of the reversal points.
        vals = self.reversals[-4:] if len(self.reversals) >= 2 \
            else self.history[-3:]
        threshold = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-4)))))
        self.thresholds[self.axis] = threshold
        log(f"cvd test: axis={self.axis} threshold={threshold:.3f} "
            f"trials={self.trial} reversals={len(self.reversals)}")
        self.axis_idx += 1
        if self.axis_idx < len(self.AXES):
            self._start_axis()

    def severity_of(self, threshold):
        return float(np.clip((threshold - self.T_NORM)
                             / (self.T_SEV1 - self.T_NORM), 0, 1))

    def result(self):
        """(cvd_type, severity, alpha, normal_vision) from the thresholds."""
        severities = {a: self.severity_of(t)
                      for a, t in self.thresholds.items()}
        best = max(severities, key=severities.get)
        sev = severities[best]
        if sev < 0.15:
            return best, 0.0, 1.0, True, severities
        alpha = 0.8 if sev < 0.35 else (1.0 if sev < 0.7 else 1.2)
        return best, round(sev, 2), alpha, False, severities
