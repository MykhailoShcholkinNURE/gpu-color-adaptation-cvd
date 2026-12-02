"""Збирання exe для Windows за допомогою PyInstaller.

Дві збірки:

  python tools\\build_exe.py          CPU: один файл dist\\CVD-Adapter.exe
                                     (~100 МБ), працює на будь-якому
                                     комп'ютері з Windows 10 2004+
  python tools\\build_exe.py --gpu    GPU: папка dist\\CVD-Adapter-GPU\\ і
                                     архів dist\\CVD-Adapter-GPU.zip; CuPy і
                                     мінімальний набір бібліотек CUDA 13 –
                                     потрібна відеокарта NVIDIA з драйвером
                                     580+, інакше застосунок сам переходить
                                     у режим CPU

У GPU-збірку йдуть лише бібліотеки, які використовує застосунок:
CUDA runtime, NVRTC (компіляція CUDA-ядер) і cuBLAS (метод «Матричний» у
розширеному режимі, той самий, що вимірювався в статті). cuFFT, cuSOLVER,
cuSPARSE і cuRAND (разом ~670 МБ) не потрібні. GPU-збірка – папка, а не
один файл: розпаковувати ~600 МБ при кожному запуску було б надто довго.

Обидві збірки приймають ключі: без ключів – простий режим, --full –
розширений, --selftest [файл] – перевірка складових.

Потрібно: pip install pyinstaller  (для --gpu ще встановлений CuPy –
python tools\\install_gpu.py)
"""

import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Research-only packages never go into an exe.
EXCLUDE_ALWAYS = ["matplotlib", "IPython", "pytest", "pptx", "qrcode",
                  "docx", "pymupdf", "fitz", "pandas", "scipy",
                  # the per-pixel GPU method falls back to the CuPy kernel
                  "numba", "llvmlite"]
EXCLUDE_GPU_STACK = ["cupy", "cupyx", "cupy_backends", "fastrlock",
                     "nvidia", "cuda"]
CUDA_DLLS = ["cudart64_*.dll", "nvrtc64_*.dll", "nvrtc-builtins64_*.dll",
             "cublas64_*.dll", "cublasLt64_*.dll"]


def make_icon(path):
    """Render the tray icon (drawn in code, no asset file) to an .ico."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, ROOT)
    from PySide6.QtWidgets import QApplication
    from cvd.simple.icons import make_icon as tray_icon
    app = QApplication.instance() or QApplication([])  # noqa: F841
    png = path.replace(".ico", ".png")
    tray_icon(True).pixmap(256, 256).save(png)
    from PIL import Image
    Image.open(png).save(path, sizes=[(16, 16), (32, 32), (48, 48),
                                      (64, 64), (128, 128), (256, 256)])


def cuda_root():
    import nvidia
    roots = [r for p in nvidia.__path__
             for r in glob.glob(os.path.join(p, "cu1*"))]
    if not roots:
        raise SystemExit("Не знайдено бібліотек CUDA з pip (nvidia/cu13). "
                         "Спершу: python tools\\install_gpu.py")
    return sorted(roots)[-1]


def main():
    gpu = "--gpu" in sys.argv[1:]
    name = "CVD-Adapter-GPU" if gpu else "CVD-Adapter"
    build = os.path.join(ROOT, "build", "exe-gpu" if gpu else "exe")
    dist = os.path.join(ROOT, "dist")
    os.makedirs(build, exist_ok=True)
    ico = os.path.join(build, "cvd.ico")
    make_icon(ico)

    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
           "--windowed", "--name", name, "--icon", ico,
           "--workpath", os.path.join(build, "work"), "--specpath", build,
           "--distpath", dist,
           "--collect-submodules", "cvd",
           "--hidden-import", "dxcam", "--collect-submodules", "dxcam",
           "--hidden-import", "comtypes.stream"]
    exclude = EXCLUDE_ALWAYS + ([] if gpu else EXCLUDE_GPU_STACK)
    if gpu:
        root = cuda_root()
        cmd += ["--onedir",
                "--collect-submodules", "cupy", "--collect-data", "cupy",
                "--collect-submodules", "cupy_backends",
                "--collect-submodules", "cupyx",
                "--collect-submodules", "cuda.pathfinder",
                "--collect-data", "cuda.pathfinder",
                "--hidden-import", "fastrlock",
                # imported by CuPy in a way the analysis misses
                "--hidden-import", "graphlib",
                "--runtime-hook", os.path.join(ROOT, "tools",
                                               "exe_cuda_hook.py"),
                "--add-data", f"{os.path.join(root, 'include')};cuda/include"]
        for pattern in CUDA_DLLS:
            for dll in glob.glob(os.path.join(root, "bin", "x86_64", pattern)):
                cmd += ["--add-binary", f"{dll};cuda/bin/x64"]
    else:
        cmd += ["--onefile"]
    for mod in exclude:
        cmd += ["--exclude-module", mod]
    cmd.append(os.path.join(ROOT, "run_tray.py"))
    if gpu:
        # CuPy's extension modules link every CUDA library, so binary
        # dependency analysis would copy the whole nvidia/ tree (1.2 GB).
        # Build from a spec instead and drop it: the DLLs the application
        # needs are already bundled under cuda/ (see CUDA_DLLS).
        spec_cmd = [sys.executable, "-m", "PyInstaller.utils.cliutils.makespec"]
        skip = {"--noconfirm", "--clean"}
        it = iter(cmd[3:])
        for a in it:
            if a in skip:
                continue
            if a in ("--workpath", "--distpath"):
                next(it)
                continue
            spec_cmd.append(a)
        subprocess.check_call(spec_cmd, cwd=ROOT)
        spec = os.path.join(build, name + ".spec")
        with open(spec, encoding="utf-8") as f:
            text = f.read()
        marker = "pyz = PYZ("
        drop = ("a.binaries = [b for b in a.binaries if not "
                "b[0].replace(chr(92), '/').startswith('nvidia/')]\n")
        assert marker in text, "unexpected spec layout"
        text = text.replace(marker, drop + marker, 1)
        with open(spec, "w", encoding="utf-8") as f:
            f.write(text)
        cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
               "--workpath", os.path.join(build, "work"),
               "--distpath", dist, spec]
    print(" ".join(cmd))
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc != 0:
        return rc

    if gpu:
        folder = os.path.join(dist, name)
        size = sum(os.path.getsize(os.path.join(d, f))
                   for d, _, fs in os.walk(folder) for f in fs)
        archive = shutil.make_archive(os.path.join(dist, name), "zip", dist,
                                      name)
        print(f"\nГотово: {folder}\\{name}.exe (папка {size / 2**20:.0f} МБ)")
        print(f"Архів для релізу: {archive} "
              f"({os.path.getsize(archive) / 2**20:.0f} МБ)")
    else:
        exe = os.path.join(dist, name + ".exe")
        print(f"\nГотово: {exe} ({os.path.getsize(exe) / 2**20:.0f} МБ)")
    print(f"Перевірка: {name}.exe --selftest звіт.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
