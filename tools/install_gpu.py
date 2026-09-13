"""Налаштування GPU-прискорення (CuPy + бібліотеки CUDA).

Вирішує дві типові проблеми:
  1. Пакет CuPy має відповідати версії CUDA драйвера
     (cupy-cuda13x для CUDA 13.x, cupy-cuda12x для CUDA 12.x).
  2. Сам пакет CuPy НЕ містить бібліотек CUDA (cudart, curand, cublas...).
     Їх дає або CUDA Toolkit, або окремі pip-пакети NVIDIA.
     Помилка 'Failure finding "curand*.dll"' — саме про це.

Запуск:  python tools/install_gpu.py
"""

import re
import subprocess
import sys

# Для CUDA 13 NVIDIA прибрала суфікс -cu13 з назв пакетів,
# для CUDA 12 суфікс -cu12 лишається.
CUDA_LIBS = {
    12: ["nvidia-cuda-runtime-cu12", "nvidia-cuda-nvrtc-cu12",
         "nvidia-cublas-cu12", "nvidia-curand-cu12",
         "nvidia-cusolver-cu12", "nvidia-cusparse-cu12",
         "nvidia-cufft-cu12", "nvidia-nvjitlink-cu12"],
    13: ["nvidia-cuda-runtime", "nvidia-cuda-nvrtc",
         "nvidia-cublas", "nvidia-curand",
         "nvidia-cusolver", "nvidia-cusparse",
         "nvidia-cufft", "nvidia-nvjitlink"],
}


def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", *args]).returncode


def driver_cuda_major():
    """Максимальна версія CUDA, яку підтримує встановлений драйвер."""
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                             timeout=20).stdout
    except FileNotFoundError:
        return None, None
    except Exception:
        return None, None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    if not m:
        return None, None
    return int(m.group(1)), f"{m.group(1)}.{m.group(2)}"


def cupy_works():
    """Перевіряє, що CuPy не лише імпортується, а й реально рахує."""
    code = (
        "import cupy as cp;"
        "a=cp.random.random((256,256),dtype=cp.float32);"
        "b=cp.asnumpy(a@a);"
        "cp.cuda.Stream.null.synchronize();"
        "d=cp.cuda.runtime.getDeviceProperties(0)['name'];"
        "print(d.decode() if isinstance(d,bytes) else d)"
    )
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True)
    if r.returncode == 0:
        return True, r.stdout.strip().splitlines()[-1]
    err = (r.stderr or "").strip().splitlines()
    return False, (err[-1][:160] if err else "невідома помилка")


def main():
    print("=" * 60)
    print("  Налаштування GPU-прискорення")
    print("=" * 60)

    major, full = driver_cuda_major()
    if major is None:
        print("\n[i] NVIDIA GPU або драйвер не виявлено (nvidia-smi недоступний).")
        print("    Застосунок працюватиме в режимі CPU — усі функції")
        print("    доступні, лише обробка повільніша.")
        return 0

    print(f"\n[OK] Драйвер NVIDIA підтримує CUDA {full}")

    if major >= 13:
        pkg, libs_key = "cupy-cuda13x", 13
    elif major == 12:
        pkg, libs_key = "cupy-cuda12x", 12
    elif major == 11:
        pkg, libs_key = "cupy-cuda11x", None
    else:
        print(f"[!] CUDA {full} не підтримується цим застосунком.")
        return 1

    # 1. Правильний пакет CuPy (прибираємо можливі конфліктні збірки)
    print(f"\n--- Крок 1: встановлення {pkg}")
    pip("uninstall", "-y", "-q", "cupy", "cupy-cuda11x",
        "cupy-cuda12x", "cupy-cuda13x")
    if pip("install", "-q", pkg) != 0:
        print(f"[ПОМИЛКА] Не вдалося встановити {pkg}")
        return 1

    ok, info = cupy_works()
    if ok:
        print(f"[OK] GPU працює: {info}")
        return 0
    print(f"[i] CuPy встановлено, але поки не працює:\n    {info}")

    # 2. Бібліотеки CUDA (у pip-пакеті CuPy їх немає)
    if libs_key is None:
        print("\n[!] Для CUDA 11 встановіть CUDA Toolkit 11.x вручну:")
        print("    https://developer.nvidia.com/cuda-toolkit-archive")
        return 1

    libs = CUDA_LIBS[libs_key]
    print(f"\n--- Крок 2: встановлення бібліотек CUDA {libs_key}.x "
          f"({len(libs)} пакетів, ~1–2 ГБ)")
    print("    Це нормально: пакет CuPy не містить самих бібліотек CUDA.")
    failed = [lib for lib in libs if pip("install", "-q", lib) != 0]
    if failed:
        print(f"[i] Не встановилися: {', '.join(failed)}")

    ok, info = cupy_works()
    if ok:
        print(f"\n[OK] GPU працює: {info}")
        return 0

    print(f"\n[ПОМИЛКА] GPU все ще недоступний:\n    {info}")
    print("\nЩо робити далі:")
    print("  1. Встановіть CUDA Toolkit від NVIDIA (найнадійніший спосіб):")
    print("     https://developer.nvidia.com/cuda-downloads")
    print(f"     Потрібна версія {libs_key}.x — вона задає CUDA_PATH")
    print("     і кладе всі потрібні DLL у систему.")
    print("  2. Після встановлення запустіть python tools\\install_gpu.py ще раз.")
    print("  3. Якщо GPU не потрібен — просто працюйте в режимі CPU:")
    print("     застосунок повністю функціональний, лише повільніший.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
