"""Console logging shared by every module of the system."""

import time


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
