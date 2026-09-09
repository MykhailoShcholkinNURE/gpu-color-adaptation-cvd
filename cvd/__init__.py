"""Система колірної адаптації графічних інтерфейсів для осіб із CVD.

Пакет розділено за функціональними блоками методу:

    color          модель кольору: симуляція M(s), дальтонізація D(α),
                   лінії плутанини, адаптивний підбір α
    gpu            CUDA-ядра та прискорення (CLAHE, попіксельне ядро)
    capture        захоплення екрана, перелік дисплеїв, оверлейні вікна
    screen_filter  конвеєр реального часу поверх усіх трьох
    screening      адаптивна процедура скринінгу колірного зору
    settings       профіль користувача, спільний для обох застосунків

Два застосунки — cvd.simple (трей) і cvd.full (вікно порівняння 2×2) —
є двома інтерфейсами над цим ядром і виконують чисельно ідентичні
перетворення.
"""

# capture must be imported before gpu: it binds the process to the
# display adapter, which CUDA initialisation would otherwise override.
from . import capture          # noqa: F401  (import order matters)
from . import gpu              # noqa: F401
from . import color, screening, screen_filter, settings  # noqa: F401
from .log import log           # noqa: F401
from .screen_filter import ScreenFilter  # noqa: F401
from .settings import Settings  # noqa: F401

__version__ = "1.0"
