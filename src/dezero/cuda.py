from __future__ import annotations

from typing import Any

import numpy as np

from dezero.backends import cuda

available = cuda.available
cupy = cuda.cupy


def to_cpu(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if available and isinstance(x, cuda.cupy.ndarray):
        return cuda.cupy.asnumpy(x)
    return np.asarray(x)


def to_gpu(x: Any) -> cuda.cupy.ndarray:
    if not available:
        raise RuntimeError("CUDA is not Available.")
    if isinstance(x, cuda.cupy.ndarray):
        return x
    return cuda.cupy.asarray(x)
