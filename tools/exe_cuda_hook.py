# PyInstaller runtime hook of the GPU build: runs before any import of the
# application. The CUDA libraries are bundled under <bundle>/cuda/ in the
# layout of a CUDA toolkit, so CuPy finds them through CUDA_PATH exactly as
# it would find an installed toolkit.
import os
import sys

_root = os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(sys.executable)),
                     "cuda")
if os.path.isdir(_root):
    os.environ["CUDA_PATH"] = _root
    for _sub in ("bin", os.path.join("bin", "x64")):
        _p = os.path.join(_root, _sub)
        if os.path.isdir(_p):
            os.add_dll_directory(_p)
            os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")
