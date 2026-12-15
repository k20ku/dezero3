from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np

from dezero.backends import cuda

if TYPE_CHECKING:
    import cupy as cupy

    def get_array_module(*args: Any):
        """Gets an appropriate NumPy-compatible module to process arguments

        This function will return their data arrays' array module for
        :class:`~dezero.Variable` arguments.

        Args:
            args: Values to determine whether NumPy or CuPy should be
                used.

        Returns:
            module: :mod:`numpy` or :mod:`cupy` is returned based
            on the types of the arguments.

        """

        return np
else:

    def get_array_module(*args: Any) -> ModuleType:
        """Gets an appropriate NumPy-compatible module to process arguments

        This function will return their data arrays' array module for
        :class:`~dezero.Variable` arguments.

        Args:
            args: Values to determine whether NumPy or CuPy should be
                used.

        Returns:
            module: :mod:`numpy` or :mod:`cupy` is returned based
            on the types of the arguments.

        """
        from dezero.core import Variable  # lazy import to avoid circular import

        arrays = [a.data if isinstance(a, Variable) else a for a in args]
        if cuda.available:
            xp: ModuleType = cuda.cupy.get_array_module(*arrays)  # pyright: ignore[reportUnknownMemberType]
            return xp
        return np
