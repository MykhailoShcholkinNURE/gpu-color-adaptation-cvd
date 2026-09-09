"""Верифікація коректності реалізації алгоритмів.

Перевіряє, що ядро cvd відповідає заявленій математичній моделі:

    Симуляція     S(x) = clip(M · x)
    Дальтонізація D(x) = clip((I + α·S·(I − M)) · x)
    Верифікація   V(x) = clip(M · clip(D · x))     <- саме послідовно

Ключовий момент: у верифікації обрізання гами виконується ПІСЛЯ
дальтонізації, а не наприкінці. Об'єднана матриця M·D дала б інший
результат, бо пропустила б проміжне обрізання — а користувач бачить
зображення таким, яким його здатен показати монітор.

Запуск:  python tools\\verify_algorithms.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
except ImportError:
    print("\n[ПОМИЛКА] Не знайдено бібліотеку numpy.\n"
          "Скрипт треба запускати у віртуальному середовищі проєкту:\n\n"
          "    .venv\\Scripts\\activate\n"
          "    python tools\\verify_algorithms.py\n\n"
          "Або просто двічі клацнути verify.bat\n")
    raise SystemExit(1)

from cvd import color                                      # noqa: E402
from cvd.screen_filter import ScreenFilter                 # noqa: E402
from cvd.settings import Settings                          # noqa: E402

I3 = np.eye(3, dtype=np.float32)
TYPES = color.CVD_TYPES
_failures = []


def check(name, cond, detail=""):
    print(f"  {'[OK]     ' if cond else '[ПОМИЛКА]'} {name}"
          + (f"   {detail}" if detail else ""))
    if not cond:
        _failures.append(name)


def apply_rgb(image_bgr, matrix):
    """Матричне перетворення в RGB з обрізанням — як у панелях."""
    rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
    out = np.clip(rgb.reshape(-1, 3) @ matrix.T, 0, 1)
    return (out.reshape(image_bgr.shape)[:, :, ::-1] * 255).astype(np.uint8)


def main():
    print("\n1. Матриця симуляції M (модель Мачадо)")
    for t in TYPES:
        check(f"{t}: ступінь 0 — зір не змінено",
              np.allclose(color.get_cvd_matrix(t, 0.0), I3, atol=1e-6))
        check(f"{t}: ступінь 0.5 — рівно посередині",
              np.allclose(color.get_cvd_matrix(t, 0.5),
                          (I3 + color.get_cvd_matrix(t, 1.0)) / 2, atol=1e-5))

    print("\n2. Матриця дальтонізації D = I + α·S·(I − M)")
    for t in TYPES:
        m = color.get_cvd_matrix(t, 1.0)
        s = color.get_error_shift_matrix(t)
        check(f"{t}: збігається з формулою",
              np.allclose(color.get_daltonization_matrix(t, 1.0, 1.0),
                          I3 + s @ (I3 - m), atol=1e-6))
        check(f"{t}: α=0 — корекції немає",
              np.allclose(color.get_daltonization_matrix(t, 1.0, 0.0),
                          I3, atol=1e-6))
        check(f"{t}: ступінь 0 — корекції немає",
              np.allclose(color.get_daltonization_matrix(t, 0.0, 1.0),
                          I3, atol=1e-6))

    print("\n3. Обрізання гами у верифікації (проміжний крок)")
    img = (np.random.default_rng(0).random((160, 160, 3)) * 255).astype(np.uint8)
    for t in TYPES:
        m = color.get_cvd_matrix(t, 1.0)
        d = color.get_daltonization_matrix(t, 1.0, 1.0)
        seq = apply_rgb(apply_rgb(img, d), m)
        comb = apply_rgb(img, (m @ d).astype(np.float32))
        diff = int(np.abs(seq.astype(int) - comb.astype(int)).max())
        rgb = (img.astype(np.float32) / 255).reshape(-1, 3)[:, ::-1]
        oog = float(np.mean((rgb @ d.T < 0) | (rgb @ d.T > 1)) * 100)
        check(f"{t}: послідовний шлях відрізняється від об'єднаного",
              diff > 0,
              f"різниця {diff} градацій, поза гамою {oog:.1f}% каналів")

    print("\n4. Фільтр екрана використовує ту саму послідовність")
    settings = Settings()
    settings.mode = "Верифікація"
    settings.severity = 1.0
    settings.alpha = 1.0
    settings.clahe = False
    filt = ScreenFilter(settings)
    for t in TYPES:
        settings.cvd_type = t
        steps = filt.steps()
        check(f"{t}: верифікація — два кроки з обрізанням", len(steps) == 2)

        f = img.astype(np.float32).reshape(-1, 3)
        for kind, mat in steps:
            f = f @ mat.T
            np.clip(f, 0, 255, out=f)
        from_filter = f.reshape(img.shape).astype(np.uint8)

        m = color.get_cvd_matrix(t, 1.0)
        d = color.get_daltonization_matrix(t, 1.0, 1.0)
        panel = apply_rgb(apply_rgb(img, d), m)
        diff = int(np.abs(from_filter.astype(int) - panel.astype(int)).max())
        check(f"{t}: фільтр і панель дають той самий результат",
              diff <= 3, f"розбіжність {diff} градацій (квантування uint8)")

    print("\n5. Корекція підвищує розрізнюваність (пари на лінії плутанини)")
    for t in TYPES:
        m = color.get_cvd_matrix(t, 1.0)
        d = color.get_daltonization_matrix(t, 1.0, 1.0)
        n = color.confusion_direction(t)
        base = np.array([.55, .55, .55], np.float32)
        c1, c2 = np.clip(base + .35 * n, 0, 1), np.clip(base - .35 * n, 0, 1)

        def perceived(c):
            return np.clip(m @ np.clip(c, 0, 1), 0, 1)

        before = np.linalg.norm(perceived(c1) - perceived(c2))
        after = np.linalg.norm(perceived(np.clip(d @ c1, 0, 1))
                               - perceived(np.clip(d @ c2, 0, 1)))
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
