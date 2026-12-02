"""Headless self-test of an installation or a frozen build.

Exercises every component the two front-ends rely on without opening a
window or the screen overlay, and writes a plain-text report. Used to
check the exe after packaging: a missing module or DLL shows up here as
a FAIL line instead of a silent crash of a windowed application.
"""

import os
import sys
import tempfile
import time
import traceback


def run(report_path=None):
    report_path = report_path or os.path.join(tempfile.gettempdir(),
                                              "cvd_selftest.txt")
    lines, failed = [], 0

    def check(name, fn):
        nonlocal failed
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            lines.append(f"OK    {name} ({(time.perf_counter() - t0) * 1000:.0f} ms)"
                         f"{': ' + detail if detail else ''}")
        except Exception:
            failed += 1
            lines.append(f"FAIL  {name}\n" + traceback.format_exc())

    lines.append(f"python {sys.version.split()[0]}, frozen="
                 f"{getattr(sys, 'frozen', False)}, exe={sys.executable}")

    def core():
        import cvd
        from cvd import gpu
        return f"cvd {cvd.__version__}; {gpu.GPU_MESSAGE}"
    check("import cvd (capture before gpu)", core)

    def transform():
        import numpy as np
        from cvd import color
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        d = color.to_bgr(color.get_daltonization_matrix('deutan', 1.0, 1.0))
        m = color.to_bgr(color.get_cvd_matrix('deutan', 1.0))
        f = frame.astype(np.float32).reshape(-1, 3)
        for mat in (d, m):                     # verification: two stages
            f = np.clip(f @ mat.T, 0, 255)
        out = f.reshape(frame.shape).astype(np.uint8)
        assert out.shape == frame.shape
        ident = color.get_daltonization_matrix('protan', 1.0, 0.0)
        assert np.allclose(ident, np.eye(3)), "D(0) must be identity"
        return f"HD frame dalton+verify on CPU, mean {out.mean():.1f}"
    check("colour transform D(α), M(s)", transform)

    def gpu_paths():
        import numpy as np
        from cvd import color, gpu
        if not gpu.CUPY_AVAILABLE:
            return f"skipped: {gpu.GPU_ERROR or gpu.GPU_MESSAGE}"
        cp = gpu.cp
        rng = np.random.default_rng(2)
        frame = rng.integers(0, 256, (2160, 3840, 3), dtype=np.uint8)
        d = color.get_daltonization_matrix('deutan', 1.0, 1.0)
        ref = np.clip(frame.astype(np.float32).reshape(-1, 3)
                      @ color.to_bgr(d).T, 0, 255).astype(np.uint8)
        # 1) uint8 CUDA kernel of the screen filter (NVRTC)
        assert gpu.CVD_KERNEL is not None, "CUDA kernel did not compile"
        src = cp.asarray(frame)
        dst = cp.empty_like(src)
        gpu.cvd_kernel_apply(src, dst, color.to_bgr(d), frame.shape[0]
                             * frame.shape[1])
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            src.set(frame)
            gpu.cvd_kernel_apply(src, dst, color.to_bgr(d),
                                 frame.shape[0] * frame.shape[1])
            out = cp.asnumpy(dst)
        ms = (time.perf_counter() - t0) / 5 * 1000
        diff = int(np.abs(out.reshape(-1, 3).astype(int) - ref).max())
        assert diff <= 2, f"kernel differs from CPU by {diff}"
        # 2) matrix method of the advanced mode (einsum -> cuBLAS)
        m = cp.asarray(d, dtype=cp.float32)
        img = cp.asarray(frame[:64, :64, ::-1], dtype=cp.float32) / 255.0
        res = cp.asnumpy(cp.clip(cp.einsum('hwc,dc->hwd', img, m), 0, 1))
        cpu = np.clip(frame[:64, :64, ::-1].astype(np.float32) / 255.0
                      @ d.T, 0, 1)
        assert np.abs(res - cpu).max() < 1e-4, "einsum mismatch"
        name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        return (f"{name}; 4K kernel incl. copies {ms:.1f} ms, "
                f"max diff vs CPU {diff}; CLAHE kernel "
                f"{'ok' if gpu.CLAHE_KERNEL is not None else 'MISSING'}; "
                f"einsum ok")
    check("GPU (CUDA kernel, cuBLAS)", gpu_paths)

    def auto_alpha():
        import numpy as np
        from cvd import color
        img = np.zeros((240, 320, 3), np.uint8)
        for k, bgr in enumerate([(0, 160, 0), (0, 0, 200), (200, 120, 0),
                                 (0, 200, 200), (230, 230, 230)]):
            img[:, k * 64:(k + 1) * 64] = bgr
        a, score = color.optimal_alpha(img, 'deutan', 1.0)
        return f"alpha* = {a}, min dE00 = {score:.2f}"
    check("Auto-α (k-means + CIEDE2000)", auto_alpha)

    def screening():
        import numpy as np
        from cvd.screening import CVDStaircase
        st = CVDStaircase(rng=np.random.default_rng(1))
        return type(st).__name__
    check("screening staircase", screening)

    def pipeline():
        from cvd.screen_filter import ScreenFilter, MAX_MOD_FREQ
        from cvd.settings import DEFAULTS

        class S:
            pass
        s = S()
        s.__dict__.update(DEFAULTS)
        s.modulate, s.mod_freq = True, 4.0
        f = ScreenFilter(s)
        steps = f.steps()
        f.modulated_alpha(0.1)
        return f"{len(steps)} step(s); modulation capped at {MAX_MOD_FREQ} Hz"
    check("screen filter pipeline (no overlay)", pipeline)

    def capture():
        if sys.platform != 'win32':
            return "skipped (not Windows)"
        from cvd import capture as cap
        cam, dev, out = cap.create_camera(0)
        if cam is None:
            raise RuntimeError("no DXGI output could be duplicated")
        frame = None
        for _ in range(20):
            frame = cam.grab()
            if frame is not None:
                break
            time.sleep(0.05)
        try:
            cam.release()
        except Exception:
            pass
        size = f"{cam.width}x{cam.height}"
        got = "frame grabbed" if frame is not None else "no new frame (static screen)"
        return f"adapter {dev}, output {out}, {size}, {got}"
    check("DXGI screen capture", capture)

    def qt():
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from cvd.simple.icons import make_icon
        app = QApplication.instance() or QApplication([])
        icon = make_icon(True)
        assert not icon.isNull()
        return "PySide6 widgets and tray icon"
    check("Qt (simple mode)", qt)

    def tk():
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        v = root.tk.call("info", "patchlevel")
        root.destroy()
        return f"Tcl/Tk {v}"
    check("Tk (advanced mode)", tk)

    def full_mode_import():
        import cvd.full.app  # noqa: F401
        return "imports without errors"
    check("advanced mode module", full_mode_import)

    lines.append(f"\n{'ALL OK' if not failed else f'{failed} FAILED'}")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    if sys.stdout is not None:
        print("\n".join(lines))
    return 1 if failed else 0
