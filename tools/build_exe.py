"""Збирання exe для Windows (лише CPU) за допомогою PyInstaller.

Повна GPU-збірка через exe непрактична: CuPy разом із бібліотеками CUDA
важить сотні мегабайтів і прив'язана до версії драйвера. Тому exe –
легка версія, що працює на будь-якому комп'ютері з Windows 10 2004+
у режимі CPU; GPU-прискорення доступне при запуску з репозиторію
(див. README).

Запуск:   python tools\\build_exe.py
Результат: dist\\CVD-Adapter.exe  (один файл, обидва режими:
           без ключів – простий режим, --full – розширений,
           --selftest – перевірка складових)

Потрібно: pip install pyinstaller
"""

import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build", "exe")
NAME = "CVD-Adapter"

# GPU stack and research-only packages stay out of the CPU build.
EXCLUDE = ["cupy", "cupyx", "cupy_backends", "fastrlock", "numba",
           "llvmlite", "nvidia", "matplotlib", "IPython", "pytest",
           "pptx", "qrcode", "docx", "pymupdf", "fitz", "pandas", "scipy"]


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


def main():
    os.makedirs(BUILD, exist_ok=True)
    ico = os.path.join(BUILD, "cvd.ico")
    make_icon(ico)
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
           "--onefile", "--windowed", "--name", NAME, "--icon", ico,
           "--workpath", os.path.join(BUILD, "work"),
           "--specpath", BUILD, "--distpath", os.path.join(ROOT, "dist"),
           "--collect-submodules", "cvd",
           "--hidden-import", "dxcam", "--collect-submodules", "dxcam",
           "--hidden-import", "comtypes.stream"]
    for mod in EXCLUDE:
        cmd += ["--exclude-module", mod]
    cmd.append(os.path.join(ROOT, "run_tray.py"))
    print(" ".join(cmd))
    rc = subprocess.call(cmd, cwd=ROOT)
    exe = os.path.join(ROOT, "dist", NAME + ".exe")
    if rc == 0 and os.path.exists(exe):
        print(f"\nГотово: {exe} ({os.path.getsize(exe) / 2**20:.0f} МБ)")
        print(f"Перевірка: {NAME}.exe --selftest звіт.txt")
    return rc


if __name__ == "__main__":
    sys.exit(main())
