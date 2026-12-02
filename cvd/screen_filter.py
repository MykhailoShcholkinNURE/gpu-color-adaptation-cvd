"""Real-time screen filter: capture -> transform -> overlay.

One pipeline serves both front-ends. It reads its parameters from a
settings object once per frame, so any interface that exposes those
attributes drives the same numerical transform.
"""

import ctypes
import sys
import threading
import time

import cv2
import numpy as np

from . import capture, color, gpu
from .log import log

# WCAG 2.3.1 "Three Flashes or Below Threshold": no more than three
# flashes in any one-second period.
MAX_MOD_FREQ = 3.0


class ScreenFilter:
    """DXGI capture -> CUDA transform -> fullscreen click-through overlay.

    Runs in its own thread; every cv2 HighGUI call stays inside it.
    Callbacks are invoked from that thread, so a GUI front-end must
    marshal them onto its own event loop.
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
    def steps(self):
        """Ordered pipeline for the current mode: ('mat', M) or ('clahe',).

        The order mirrors the still-image pipeline: correct first,
        enhance local contrast second, apply the perception model last,
        so verification shows what the user really receives.

        Verification keeps TWO matrices instead of the product M*D,
        because the intermediate must be clipped to the display gamut:
        about 8% of channels fall outside [0,255] after daltonization,
        and skipping that clip misstates perception by up to ~13% per
        channel.
        """
        s = self.settings
        m = color.get_cvd_matrix(s.cvd_type, s.severity)
        if s.mode == "Симуляція":
            # Simulation is a perception model, never contrast-enhanced.
            return [('mat', color.to_bgr(m))]

        d = color.get_daltonization_matrix(s.cvd_type, s.severity, s.alpha)
        steps = [('mat', color.to_bgr(d))]
        if s.clahe and gpu.CLAHE_KERNEL is not None \
                and gpu.CVD_KERNEL is not None:
            steps.append(('clahe',))
        if s.mode == "Верифікація":
            steps.append(('mat', color.to_bgr(m)))
        return steps

    def modulated_alpha(self, t):
        """Time-varying gain: colours with a large error term shimmer.

        A dichromat loses a chromatic dimension but keeps normal temporal
        sensitivity, so varying alpha moves each colour by an amount
        proportional to its error term S(I-M)x - confusable regions
        acquire temporal contrast while correctly perceived ones stay
        nearly still, and the visual system extracts the contour from
        motion instead of colour. The mode is off by default.

        Frequency is capped at MAX_MOD_FREQ: one modulation period is one
        flash in the WCAG sense, and at the default amplitude the luminance
        swing exceeds the WCAG general-flash threshold on up to ~46% of a
        10-degree field (experiment 9), so only the "three flashes or
        below" route of WCAG 2.3.1 keeps the mode safe.
        """
        s = self.settings
        freq = min(float(s.mod_freq), MAX_MOD_FREQ)
        phase = (t * freq) % 1.0
        if s.mod_wave == "Синус":
            osc = np.sin(2 * np.pi * phase)
        elif s.mod_wave == "Трикутник":
            osc = 4 * abs(phase - 0.5) - 1
        else:
            osc = 1.0 if phase < 0.5 else -1.0
        return float(np.clip(s.alpha + float(s.mod_amp) * osc, 0.0, 2.5))

    def _modulated_matrix(self, alpha):
        s = self.settings
        m = color.get_cvd_matrix(s.cvd_type, s.severity)
        if s.mode == "Симуляція":
            eff = m
        else:
            d = color.get_daltonization_matrix(s.cvd_type, s.severity, alpha)
            eff = d if s.mode == "Дальтонізація" else m @ d
        return color.to_bgr(eff)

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

        camera, dev, out = capture.create_camera(self.settings.monitor_idx)
        if camera is None:
            # Stale DXGI enumeration (monitor un/plugged): reload & retry.
            capture.reload_dxcam()
            camera, dev, out = capture.create_camera(self.settings.monitor_idx)
        if camera is None:
            self.running = False
            self.on_status("Не вдалося створити захоплення екрана на жодному "
                           "адаптері. Оновіть список моніторів і спробуйте "
                           "ще раз.")
            self.on_stopped()
            return

        # Window placement: match a GDI rect to the captured output by
        # resolution (+primary flag); fall back to the primary monitor.
        rects = capture.enum_monitor_rects()
        mon_rect = rects[0]
        matched = [r for r in rects
                   if r[2] == camera.width and r[3] == camera.height]
        if len(matched) == 1:
            mon_rect = matched[0]
        elif matched:
            prim = [r for r in matched if r[4]]
            mon_rect = prim[0] if prim else matched[0]

        use_gpu = gpu.CUPY_AVAILABLE
        cp = gpu.cp
        win = self.WINDOW
        # cv2.WINDOW_OPENGL is deliberately NOT used: its GL context
        # leaves Tk widgets unpainted on Windows (black until hovered),
        # because both fight over the same drawing surface.
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        # Place the window on the selected monitor BEFORE going
        # fullscreen - fullscreen applies to the monitor it is on.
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
        no_frame_since = time.perf_counter()
        try:
            while self.running:
                s = self.settings
                t_grab = time.perf_counter()
                # Non-blocking capture: grab() returns None when the
                # screen has not changed and, unlike get_latest_frame(),
                # never hangs the thread if capture silently dies.
                frame = camera.grab()
                grab_acc += (time.perf_counter() - t_grab) * 1000.0
                if frame is None:
                    # Modulation must keep animating on a static screen.
                    if s.modulate and last_frame is not None:
                        frame = last_frame
                    else:
                        cv2.waitKey(1)
                        if overlay_hwnd:
                            capture.insert_below(overlay_hwnd, self.panel_hwnd)
                        if time.perf_counter() - no_frame_since > 5.0:
                            self.on_status("Немає кадрів ≥5 с — зупиніть "
                                           "фільтр і оновіть список моніторів "
                                           "(конфігурація дисплеїв змінилась).")
                            no_frame_since = time.perf_counter()
                        time.sleep(0.004)
                        continue
                else:
                    last_frame = frame
                    no_frame_since = time.perf_counter()

                # Content-adaptive gain: re-analyse the palette about
                # once per second and ease alpha toward the optimum.
                if (s.auto_alpha and not s.modulate
                        and time.perf_counter() - t_auto > 1.0):
                    t_auto = time.perf_counter()
                    # Skip unchanged screens: otherwise the gain keeps
                    # drifting on a still image and colours visibly crawl.
                    thumb = frame[::32, ::32].astype(np.int16)
                    if (auto_thumb is None or thumb.shape != auto_thumb.shape
                            or np.abs(thumb - auto_thumb).mean() > 2.0):
                        auto_thumb = thumb
                        try:
                            a_new, _ = color.optimal_alpha(
                                frame, s.cvd_type, s.severity, k=6,
                                fallback=s.alpha)
                            # Dead zone: small differences are ignored so
                            # the gain settles instead of oscillating.
                            if abs(a_new - s.alpha) > 0.15:
                                s.alpha = round(
                                    s.alpha + 0.5 * (a_new - s.alpha), 2)
                                self.on_alpha(s.alpha)
                        except Exception as e:
                            log(f"auto-alpha (screen) failed: {e}")

                # CLAHE statistics: refreshed a few times per second from
                # a 1/8-scale copy. The per-pixel apply stays on the GPU.
                if (s.clahe and gpu.CLAHE_KERNEL is not None and use_gpu
                        and gpu.CVD_KERNEL is not None
                        and time.perf_counter() - t_luts > 0.2):
                    t_luts = time.perf_counter()
                    try:
                        luts_gpu = cp.asarray(gpu.clahe_luts(frame).ravel())
                    except Exception as e:
                        log(f"clahe luts failed: {e}")
                        luts_gpu = None

                # Matrices are rebuilt only when settings change; under
                # temporal modulation the gain changes every frame, and a
                # 3x3 rebuild is negligible next to the per-pixel work.
                if s.modulate:
                    mod_alpha = self.modulated_alpha(
                        time.perf_counter() - t_mod_start)
                    steps = [('mat', self._modulated_matrix(mod_alpha))]
                    matrices_gpu, matrix_key = None, None
                else:
                    key = (s.mode, s.cvd_type, round(float(s.severity), 2),
                           round(float(s.alpha), 2), bool(s.clahe))
                    if key != matrix_key:
                        steps = self.steps()
                        matrices_gpu, matrix_key = None, key

                t0 = time.perf_counter()
                if use_gpu:
                    # Preallocated buffers + the 0..255 trick: the
                    # transform is linear, so the /255 and *255 round trip
                    # is unnecessary.
                    if gpu_buf is None or gpu_buf[0] != frame.shape:
                        h, w = frame.shape[:2]
                        if gpu.CVD_KERNEL is not None:
                            # Kernel path: two uint8 buffers are enough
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

                    if gpu.CVD_KERNEL is not None:
                        in8.set(frame)
                        src, dst = in8, o8
                        for step in steps:
                            if step[0] == 'mat':
                                # Clipping happens inside the kernel, so
                                # every stage lands back in range.
                                gpu.cvd_kernel_apply(src, dst, step[1], npix)
                                src, dst = dst, src
                            elif luts_gpu is not None:
                                h_, w_ = frame.shape[:2]
                                gpu.clahe_kernel_apply(src, luts_gpu, w_, h_)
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
                            # Clip after EVERY stage: an intermediate
                            # outside the display gamut is not what the
                            # eye would actually receive.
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
                        # CLAHE is GPU-only: on the CPU path it would
                        # cost more than the rest of the pipeline.
                    out_img = f.reshape(frame.shape).astype(np.uint8)
                proc_acc += (time.perf_counter() - t0) * 1000.0

                if s.cursor and pt is not None:
                    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                    # GetCursorPos is in virtual-desktop coordinates while
                    # the frame starts at this monitor's own origin, so a
                    # cursor on another monitor must not be drawn at all.
                    self._draw_cursor(out_img, pt.x - mon_rect[0],
                                      pt.y - mon_rect[1])

                t0 = time.perf_counter()
                cv2.imshow(win, out_img)
                cv2.waitKey(1)
                show_acc += (time.perf_counter() - t0) * 1000.0

                if overlay_hwnd is None:
                    hwnd = capture.find_own_window(win)
                    if hwnd:
                        overlay_hwnd = hwnd
                        ok = capture.exclude_from_capture(hwnd,
                                                          click_through=True)
                        capture.insert_below(hwnd, self.panel_hwnd)
                        if not ok:
                            self.on_status("УВАГА: виключення із захоплення "
                                           "не спрацювало (потрібна "
                                           "Windows 10 2004+).")
                else:
                    # Activation changes (the user clicking windows under
                    # the overlay) push it down the z-order.
                    capture.insert_below(overlay_hwnd, self.panel_hwnd)

                frames += 1
                now = time.perf_counter()
                if now - t_fps >= 1.0:
                    fps = frames / (now - t_fps)
                    # The stage breakdown makes the bottleneck visible: at
                    # 4K it is capture and display, not the transform.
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
            # HighGUI event loop must run afterwards or an empty window
            # is left on screen.
            try:
                cv2.destroyWindow(win)
                for _ in range(5):
                    cv2.waitKey(1)
            except Exception:
                pass
            log("screen filter stopped")
            self.on_stopped()
