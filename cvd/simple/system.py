"""Windows integration of the tray application: autostart and hotkey."""

import ctypes
import ctypes.wintypes as wt
import os
import sys
import threading

from .. import capture
from ..log import log

HOTKEY_TEXT = "Ctrl+Alt+C"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "CVDColorAdapt"


def autostart_command():
    """Command written to the Run key.

    An absolute path to the launcher is used because entries in that key
    start with an unrelated working directory.
    """
    if getattr(sys, 'frozen', False):
        return f'"{sys.executable}"'
    exe = sys.executable
    # pythonw keeps a console window from flashing on every login.
    if exe.lower().endswith("python.exe"):
        alt = exe[:-len("python.exe")] + "pythonw.exe"
        if os.path.exists(alt):
            exe = alt
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    return f'"{exe}" "{os.path.join(root, "run_tray.py")}"'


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
        log(f"autostart change failed: {e}")
        return False


def refresh_autostart():
    """Rewrite the Run entry if it points somewhere else.

    The stored command holds an absolute path, so moving or reinstalling
    the project would otherwise leave Windows launching a file that is no
    longer there.
    """
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            stored, _ = winreg.QueryValueEx(key, RUN_VALUE)
    except Exception:
        return
    if stored != autostart_command():
        log("autostart entry refreshed to the current location")
        set_autostart(True)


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
            log("hotkey registration failed (already taken?)")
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
    filter to stay below it) keeps it readable and clickable. While the
    filter is off the window stays ordinary, so screenshots of the
    interface still work.
    """
    if sys.platform != 'win32':
        return
    try:
        hwnd = int(widget.winId())
        screen_filter.panel_hwnd = hwnd
        if screen_filter.running:
            capture.exclude_from_capture(hwnd, click_through=False)
        else:
            capture.restore_capture(hwnd)
    except Exception as e:
        log(f"panel exclusion failed: {e}")


def release_from_filter(widget, screen_filter):
    """Undo keep_above_filter when the window is closed."""
    if sys.platform != 'win32':
        return
    try:
        hwnd = int(widget.winId())
        if screen_filter.panel_hwnd == hwnd:
            screen_filter.panel_hwnd = None
        capture.restore_capture(hwnd)
    except Exception as e:
        log(f"panel restore failed: {e}")
