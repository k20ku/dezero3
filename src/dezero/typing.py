from collections.abc import Sequence
from typing import Any, SupportsIndex, TypeAlias

import numpy as np

import dezero.backends.cuda

xp = np

type NDArray = dezero.backends.NDArray
ndarray = dezero.backends.ndarray

Shape: TypeAlias = tuple[int, ...]
AnyShape: TypeAlias = tuple[Any, ...]

# Anything that can be coerced to a shape tuple
ShapeLike: TypeAlias = SupportsIndex | Sequence[SupportsIndex]

Sizes: TypeAlias = Sequence[int]
