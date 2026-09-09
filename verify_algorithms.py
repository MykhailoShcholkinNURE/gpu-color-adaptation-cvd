"""Верифікація коректності реалізації алгоритмів.

Перевіряє, що код відповідає заявленій математичній моделі:

    Симуляція     S(x) = clip(M · x)
    Дальтонізація D(x) = clip((I + α·S·(I − M)) · x)
    Верифікація   V(x) = clip(M · D(x))          <- саме послідовно

Ключовий момент: у верифікації обрізання гами виконується ПІСЛЯ
дальтонізації, а не наприкінці. Об'єднана матриця M·D дала б інший
результат, бо пропустила б проміжне обрізання — а користувач бачить
зображення таким, яким його здатен показати монітор.

Запуск:  python verify_algorithms.py
"""

import types
import importlib.util
import os
import sys

try:
    import numpy as np
except ImportError:
    print("\n[ПОМИЛКА] Не знайдено бібліотеку numpy.\n"
          "Скрипт треба запускати у віртуальному середовищі проєкту:\n\n"
          "    .venv\\Scripts\\activate\n"
          "    python verify_algorithms.py\n\n"
          "Або просто двічі клацнути verify.bat\n")
    raise SystemExit(1)

_HERE = os.path.dirname(os.path.abspath(__file__))
_APP = os.path.join(_HERE, "gui_app_comparison.py")
if not os.path.exists(_APP):
    print(f"\n[ПОМИЛКА] Поруч немає файлу gui_app_comparison.py\n"
          f"Очікувався тут: {_APP}\n")
    raise SystemExit(1)

spec = importlib.util.spec_from_file_location("app", _APP)
app_mod = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(app_mod)
except ImportError as e:
    print(f"\n[ПОМИЛКА] Не вистачає бібліотеки: {e}\n"
          "Запустіть у віртуальному середовищі проєкту (verify.bat)\n")
    raise SystemExit(1)


class MathOnly(app_mod.CVDComparisonApp):
    """Лише математичні методи, без побудови інтерфейсу."""
    def __init__(self):
        pass


I3 = np.eye(3, dtype=np.float32)
TYPES = ('protan', 'deutan', 'tritan')
_failures = []


def check(name, cond, detail=""):
    print(f"  {'[OK]     ' if cond else '[ПОМИЛКА]'} {name}"
          + (f"   {detail}" if detail else ""))
    if not cond:
        _failures.append(name)


def main():
    a = MathOnly()

    print("\n1. Матриця симуляції M (модель Мачадо)")
    for t in TYPES:
        check(f"{t}: ступінь 0 — зір не змінено",
              np.allclose(a.get_cvd_matrix(t, 0.0), I3, atol=1e-6))
        check(f"{t}: ступінь 0.5 — рівно посередині",
              np.allclose(a.get_cvd_matrix(t, 0.5),
                          (I3 + a.get_cvd_matrix(t, 1.0)) / 2, atol=1e-5))

    print("\n2. Матриця дальтонізації D = I + α·S·(I − M)")
    for t in TYPES:
        m = a.get_cvd_matrix(t, 1.0)
        s = a.get_error_shift_matrix(t)
        check(f"{t}: збігається з формулою",
              np.allclose(a.get_daltonization_matrix(t, 1.0, 1.0),
                          I3 + s @ (I3 - m), atol=1e-6))
        check(f"{t}: α=0 — корекції немає",
              np.allclose(a.get_daltonization_matrix(t, 1.0, 0.0),
                          I3, atol=1e-6))
        check(f"{t}: ступінь 0 — корекції немає",
              np.allclose(a.get_daltonization_matrix(t, 0.0, 1.0),
                          I3, atol=1e-6))

    print("\n3. Обрізання гами у верифікації (проміжний крок)")
    img = (np.random.default_rng(0).random((160, 160, 3)) * 255).astype(np.uint8)
    for t in TYPES:
        m = a.get_cvd_matrix(t, 1.0)
        d = a.get_daltonization_matrix(t, 1.0, 1.0)
        seq = a.process_matrix_cpu(a.process_matrix_cpu(img, d), m)
        comb = a.process_matrix_cpu(img, (m @ d).astype(np.float32))
        diff = int(np.abs(seq.astype(int) - comb.astype(int)).max())
        rgb = (img.astype(np.float32) / 255).reshape(-1, 3)[:, ::-1]
        oog = float(np.mean((rgb @ d.T < 0) | (rgb @ d.T > 1)) * 100)
        check(f"{t}: послідовний шлях відрізняється від об'єднаного",
              diff > 0, f"різниця {diff} градацій, поза гамою {oog:.1f}% каналів")

    print("\n4. Фільтр екрана використовує ту саму послідовність")
    for t in TYPES:
        a.cvd_type_var = types.SimpleNamespace(get=lambda t=t: t)
        a.severity_var = types.SimpleNamespace(get=lambda: 1.0)
        a.alpha_var = types.SimpleNamespace(get=lambda: 1.0)
        a.rt_mode_var = types.SimpleNamespace(get=lambda: "Верифікація")
        mats = a._rt_matrices_bgr()
        check(f"{t}: верифікація — два кроки з обрізанням", len(mats) == 2)

        f = img.astype(np.float32).reshape(-1, 3)
        for mm in mats:
            f = f @ mm.T
            np.clip(f, 0, 255, out=f)
        filt = f.reshape(img.shape).astype(np.uint8)

        m = a.get_cvd_matrix(t, 1.0)
        d = a.get_daltonization_matrix(t, 1.0, 1.0)
        panel = a.process_matrix_cpu(a.process_matrix_cpu(img, d), m)
        diff = int(np.abs(filt.astype(int) - panel.astype(int)).max())
        check(f"{t}: фільтр і панель дають той самий результат",
              diff <= 3, f"розбіжність {diff} градацій (квантування uint8)")

    print("\n5. Корекція підвищує розрізнюваність (пари на лінії плутанини)")
    for t in TYPES:
        m = a.get_cvd_matrix(t, 1.0)
        d = a.get_daltonization_matrix(t, 1.0, 1.0)
        _, _, vt = np.linalg.svd(m)
        n = vt[-1]
        base = np.array([.55, .55, .55], np.float32)
        c1, c2 = np.clip(base + .35 * n, 0, 1), np.clip(base - .35 * n, 0, 1)
        per = lambda c: np.clip(m @ np.clip(c, 0, 1), 0, 1)
        before = np.linalg.norm(per(c1) - per(c2))
        after = np.linalg.norm(per(np.clip(d @ c1, 0, 1))
                               - per(np.clip(d @ c2, 0, 1)))
        check(f"{t}: розрізнюваність зросла", after > before,
              f"{before:.3f} -> {after:.3f}")

    print("\n" + "=" * 58)
    if _failures:
        print(f"ЗНАЙДЕНО ПРОБЛЕМИ ({len(_failures)}):")
        for f in _failures:
            print(f"  - {f}")
        return 1
    print("ПІДСУМОК: реалізація відповідає математичній моделі.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
