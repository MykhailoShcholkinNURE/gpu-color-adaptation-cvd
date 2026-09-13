"""Діагностика середовища: перевіряє всі залежності та можливості.

Запуск:  python check_env.py
"""

import sys
import platform


def check(name, fn, required=True, hint=""):
    try:
        detail = fn()
        print(f"  [OK]      {name:<22} {detail}")
        return True
    except Exception as e:
        tag = "[ПОМИЛКА]" if required else "[  --  ]"
        msg = str(e).split('\n')[0][:60]
        print(f"  {tag} {name:<22} {msg}")
        if hint:
            print(f"            -> {hint}")
        return False


def main():
    print(f"\nСистема: {platform.system()} {platform.release()}  "
          f"Python {sys.version.split()[0]} ({platform.architecture()[0]})")
    print("\nОбов'язкові компоненти:")

    ok = True

    def _numpy():
        import numpy
        return f"v{numpy.__version__}"

    def _cv2():
        import cv2
        return f"v{cv2.__version__}"

    def _pil():
        import PIL
        return f"v{PIL.__version__}"

    def _tk():
        import tkinter
        return f"Tcl/Tk {tkinter.TkVersion}"

    ok &= check("numpy", _numpy)
    ok &= check("opencv-python", _cv2)
    ok &= check("pillow", _pil)
    ok &= check("tkinter", _tk, hint="перевстановіть Python з python.org")

    print("\nФільтр екрана в реальному часі (лише Windows):")

    def _dxcam():
        import dxcam
        info = dxcam.output_info().strip().replace('\n', ' | ')
        return info[:70] if info else "виходи не знайдено"

    win = sys.platform == 'win32'
    if win:
        check("dxcam", _dxcam, required=False,
              hint="pip install dxcam")
        build = sys.getwindowsversion().build
        if build >= 19041:
            print(f"  [OK]      {'Windows build':<22} {build} "
                  f"(підтримка WDA_EXCLUDEFROMCAPTURE)")
        else:
            print(f"  [УВАГА]   {'Windows build':<22} {build} "
                  f"— потрібен 19041+ (Win10 2004), інакше буде "
                  f"петля захоплення")
    else:
        print("  [  --  ]   не Windows — фільтр екрана недоступний, "
              "решта функцій працює")

    print("\nПрискорення GPU (опційно):")

    def _gpu_diagnosis():
        """Report GPU status, separating the distinct failure modes."""
        import subprocess

        # 1. Is there a driver / GPU at all?
        driver_cuda = None
        try:
            out = subprocess.run(['nvidia-smi'], capture_output=True,
                                 text=True, timeout=15).stdout
            for line in out.splitlines():
                if 'CUDA Version' in line:
                    driver_cuda = line.split('CUDA Version:')[1].split()[0]
                    break
            if driver_cuda:
                print(f"  [OK]      {'драйвер NVIDIA':<22} "
                      f"підтримує CUDA {driver_cuda}")
            else:
                print(f"  [OK]      {'драйвер NVIDIA':<22} знайдено")
        except FileNotFoundError:
            print(f"  [  --  ] {'драйвер NVIDIA':<22} nvidia-smi не знайдено "
                  f"— GPU відсутній або драйвер не встановлено")
        except Exception as e:
            print(f"  [  --  ] {'драйвер NVIDIA':<22} {str(e)[:50]}")

        # 2. Is CuPy importable, and which CUDA build is it?
        try:
            import cupy as cp
        except ImportError:
            print(f"  [  --  ] {'cupy':<22} не встановлено")
            print("            -> pip install cupy-cuda12x (для CUDA 12.x)")
            return
        build = getattr(cp, '__version__', '?')
        print(f"  [OK]      {'cupy (імпорт)':<22} v{build}")

        # 3. Can it actually run? This is where a copied .venv, a wrong
        #    cupy-cudaXXx build or an old driver shows up.
        try:
            dev = cp.cuda.runtime.getDeviceProperties(0)
            name = dev['name']
            name = name.decode() if isinstance(name, bytes) else name
            a = cp.random.random((512, 512), dtype=cp.float32)
            _ = cp.asnumpy(a @ a)
            cp.cuda.Stream.null.synchronize()
            rt = cp.cuda.runtime.runtimeGetVersion()
            print(f"  [OK]      {'cupy (обчислення)':<22} {name} | "
                  f"CUDA runtime {rt // 1000}.{(rt % 1000) // 10}")
        except Exception as e:
            print(f"  [ПОМИЛКА] {'cupy (обчислення)':<22} "
                  f"{type(e).__name__}: {str(e).splitlines()[0][:70]}")
            print("            -> CuPy встановлено, але CUDA не працює.")
            print("            -> Найчастіше: теку .venv скопійовано з "
                  "іншого ПК,")
            print("               або встановлено CuPy не під ту версію "
                  "CUDA.")
            if driver_cuda:
                major = driver_cuda.split('.')[0]
                pkg = 'cupy-cuda12x' if major in ('12', '13') \
                    else f'cupy-cuda{major}x'
                print(f"            -> Виправлення: pip uninstall -y cupy "
                      f"cupy-cuda11x cupy-cuda12x")
                print(f"                            pip install {pkg}")
            else:
                print("            -> GPU не виявлено: працюйте в режимі "
                      "CPU (усе працює, лише повільніше).")

    def _numba():
        from numba import cuda
        return "CUDA доступна" if cuda.is_available() else "CUDA недоступна"

    _gpu_diagnosis()
    check("numba", _numba, required=False,
          hint="pip install numba (лише для методу 'Попіксельний' на GPU)")

    print()
    if ok:
        print("Обов'язкові компоненти на місці — застосунок запуститься.")
        print("Запуск простого режиму:     run_tray.bat")
        print("Запуск розширеного режиму:  run.bat")
    else:
        print("Є проблеми з обов'язковими компонентами (див. вище).")
    print()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
