"""Запуск простого режиму — застосунок в області сповіщень.

Той самий файл є точкою входу зібраного exe, тому він приймає ключі:
  --full                 розширений режим (вікно порівняння 2×2)
  --selftest [файл]      перевірка складових без вікон, звіт у файл
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _run():
    args = sys.argv[1:]
    if args and args[0] == "--full":
        from cvd.full.app import main as full_main
        full_main()
        return 0
    if args and args[0] == "--selftest":
        from cvd.selftest import run as selftest
        return selftest(args[1] if len(args) > 1 else None)
    from cvd.simple.app import main
    return main()


if __name__ == "__main__":
    sys.exit(_run())
