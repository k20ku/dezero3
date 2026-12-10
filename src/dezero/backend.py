import numpy

import dezero.core
from dezero.backends import cuda


def get_array_module(*args: dezero.core.Variable | cuda.NDArray):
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
    if cuda.available:
        arrays = []
        for arg in args:
            # Unwrap arrays
            if isinstance(arg, dezero.core.Variable):
                array = arg.data
            else:
                array = arg
            arrays.append(array)
        if cuda.available:
            return cuda.cupy.get_array_module(*arrays)
    return numpy
