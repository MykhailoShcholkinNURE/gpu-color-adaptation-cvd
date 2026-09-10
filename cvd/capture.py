"""Screen capture: display enumeration, DXGI access, overlay windows.

Imported before :mod:`cvd.gpu` on purpose - see _pin_capture_adapter.
"""

import ctypes
import re
import sys

from .log import log

# Window styles used by the fullscreen overlay and the control panels.
_GWL_EXSTYLE = -20
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_LAYERED = 0x00080000
_LWA_ALPHA = 0x00000002
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_HWND_TOPMOST, _HWND_NOTOPMOST = -1, -2
_SWP_NOMOVE, _SWP_NOSIZE, _SWP_NOACTIVATE = 0x0002, 0x0001, 0x0010


def _claim_dpi_awareness():
    """Claim per-monitor DPI awareness before anything else sets it.

    OpenCV settles for system awareness when it initialises, and neither
    Qt nor Tk can raise it afterwards - the interface then gets
    bitmap-stretched on a scaled display and the fullscreen overlay is
    positioned in virtualised, not physical, pixels.
    """
    if sys.platform != 'win32':
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


_claim_dpi_awareness()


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
    """Human-readable list matching the indices used by the filter."""
    outs = dxcam_outputs()
    if outs:
        return [f"D{o['dev']}:O{o['out']}  {o['w']}×{o['h']}"
                + (" (основний)" if o['primary'] else "") for o in outs]
    return [f"{i}: {r[2]}×{r[3]}" + (" (основний)" if r[4] else "")
            for i, r in enumerate(enum_monitor_rects())]


def reload_dxcam():
    """Re-import dxcam so its DXGI enumeration matches the current setup.

    dxcam caches the output list at import time, so unplugging a monitor
    leaves it describing hardware that is no longer there.
    """
    try:
        import importlib
        import sys as _sys
        if 'dxcam' in _sys.modules:
            import dxcam
            importlib.reload(dxcam)
            log("dxcam reloaded (display config refresh)")
    except Exception as e:
        log(f"dxcam reload failed: {e}")


def create_camera(monitor_idx=0):
    """Open duplication for the chosen output, else for any that works.

    Brute force over every (device, output) pair is required on hybrid
    iGPU+dGPU systems, where duplication works only on the adapter
    driving the output; the others raise DXGI_ERROR_UNSUPPORTED.
    Returns (camera, device_idx, output_idx).
    """
    import dxcam
    outputs = dxcam_outputs()
    idx = max(0, int(monitor_idx))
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


def find_own_window(title):
    """Find a window with this title that belongs to THIS process.

    Both applications name their overlay the same way, and the tray can
    launch the workbench, so a plain FindWindowW may hand back the other
    process's overlay - which would then be styled and raised instead of
    ours, leaving the real overlay unstyled and invisible.
    """
    import ctypes.wintypes as wt
    user32 = ctypes.windll.user32
    own_pid = ctypes.windll.kernel32.GetCurrentProcessId()
    result = []

    def cb(hwnd, lparam):
        length = user32.GetWindowTextLengthW(hwnd)
        if length:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if buf.value == title:
                pid = wt.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value == own_pid:
                    result.append(hwnd)
                    return False
        return True

    proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p,
                              ctypes.c_void_p)(cb)
    user32.EnumWindows(proc, 0)
    return result[0] if result else None


def _set_window_pos(hwnd, insert_after):
    """SetWindowPos with explicit pointer types.

    HWND_TOPMOST is (HWND)-1. Passed as a plain Python int, ctypes widens
    it to a 32-bit -1, which on x64 is not the same pointer at all: the
    call then silently does nothing and the overlay never becomes
    topmost, so any window dragged over it hides the filter.
    """
    user32 = ctypes.windll.user32
    user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_uint]
    user32.SetWindowPos.restype = ctypes.c_bool
    return bool(user32.SetWindowPos(
        ctypes.c_void_p(hwnd), ctypes.c_void_p(insert_after), 0, 0, 0, 0,
        _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE))


def assert_topmost(hwnd):
    """Re-assert HWND_TOPMOST without activating the window."""
    return _set_window_pos(hwnd, _HWND_TOPMOST)


def insert_below(hwnd, above_hwnd):
    """Keep hwnd topmost but directly below another window."""
    if above_hwnd and ctypes.windll.user32.IsWindow(above_hwnd):
        return _set_window_pos(hwnd, above_hwnd)
    return assert_topmost(hwnd)


def exclude_from_capture(hwnd, click_through=False):
    """Topmost + excluded from screen capture (+ optional click-through).

    Without the exclusion the filter captures its own output and the
    feedback loop saturates the screen within a few frames. Control
    panels are excluded too, so the user sees the real panel rather than
    a colour-filtered copy of it.

    Click-through needs WS_EX_LAYERED together with WS_EX_TRANSPARENT.
    Measured, not assumed: with WS_EX_TRANSPARENT alone a synthetic
    click on a button under the overlay never arrives and the screen
    becomes unusable. The layered surface must then be given an explicit
    alpha, because Windows creates it at alpha 0 - that is what made the
    overlay invisible until another window forced a repaint, and it left
    the settings panel an empty transparent frame.

    Control panels get no extra styles at all: they must stay clickable
    and Qt renders a layered window as an empty frame.
    """
    user32 = ctypes.windll.user32
    if click_through:
        ex = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
        # NOACTIVATE: the overlay must never steal activation, so
        # clicking "through" it does not disturb the z-order.
        # TOOLWINDOW keeps it out of Alt+Tab and the taskbar.
        ex |= (_WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE
               | _WS_EX_TOOLWINDOW)
        user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, ex)
        user32.SetLayeredWindowAttributes(hwnd, 0, 255, _LWA_ALPHA)
    assert_topmost(hwnd)
    return bool(user32.SetWindowDisplayAffinity(hwnd,
                                                _WDA_EXCLUDEFROMCAPTURE))


def restore_capture(hwnd):
    """Undo exclude_from_capture: capturable and no longer topmost.

    Applied to control panels once the filter stops, so the user can
    take an ordinary screenshot of the interface again.
    """
    ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0)     # WDA_NONE
    _set_window_pos(hwnd, _HWND_NOTOPMOST)
