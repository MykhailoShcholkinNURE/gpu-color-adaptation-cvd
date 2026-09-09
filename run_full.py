"""Запуск розширеного режиму — вікно порівняння 2×2."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cvd.full.app import main  # noqa: E402

if __name__ == "__main__":
    main()
