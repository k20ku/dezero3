from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING

import numpy as np

available = False

if TYPE_CHECKING:
    import cupy

    type NDArray = np.ndarray | cupy.ndarray
    ndarray = cupy.ndarray
    Device = cupy.cuda.Device
    available: bool
    _resolution_error: Exception | None
else:
    available = False
    _resolution_error = None
    # for `xp is dezero.backends.cuda.cupy` to always work
    cupy = object()

    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no CUDA device found")
        # Fail early if the cuBLAS library of this cupy build is not loadable.
        cp.cuda.cublas.getVersion  # raises ImportError if libcublas is missing
        cupy = cp
        available = True
        ndarray = cp.ndarray
        Device = cp.cuda.Device
        type NDArray = np.ndarray | cp.ndarray
    except Exception as e:
        _resolution_error = e
        type NDArray = np.ndarray

        # Dummy classes so that `isinstance(x, cuda.ndarray)` is always valid.
        class Device:
            pass

        class ndarray:
            pass


def check_cuda_available():
    """Checks if CUDA is available.

    When CUDA is correctly set up, nothing happens.
    Otherwise it raises ``RuntimeError``.
    """
    if not available:
        msg = "CUDA environment is not correctly set up"
        msg += str(_resolution_error)
        raise RuntimeError(msg)
    if not getattr(check_cuda_available, "_already_warned", False):
        warnings.warn(
            "cuDNN is not enabled.\n"
            + "Please reinstall CuPy after you install cudnn\n"
        )
        check_cuda_available._already_warned = True


# ------------------------------------------------------------------------------
# Function result memoization
# ------------------------------------------------------------------------------
def memoize(for_each_device=False):
    """Makes a function memoizing the result for each argument and device.

    This is a similar version of :func:`cupy.memoize`. The difference is that
    this function can be used in the global scope even if CUDA is not
    available. In such case, this function does nothing.

    .. note::
       This decorator acts as a dummy if CUDA is not available. It cannot be
       used for general purpose memoization even if ``for_each_device`` is set
       to False.

    """
    if available:
        return cupy.memoize(for_each_device)

    def dummy_decorator(f):
        @functools.wraps(f)
        def ret(*args, **kwargs):
            return f(*args, **kwargs)

        return ret

    return dummy_decorator


def clear_memo():
    """Clears the memoized results for all functions decorated by memoize.

    This function works like :func:`cupy.clear_memo` as a counterpart for
    :func:`dezero.backends.cuda.memoize`. It can be used even if CUDA is
    not available. In such a case, this function does nothing.

    """
    if available:
        cupy.clear_memo()


# ------------------------------------------------------------------------------
# Kernel definition utility
# ------------------------------------------------------------------------------
@memoize()
def elementwise(in_params, out_params, operation, name, **kwargs):
    """Creates an elementwise kernel function.

    This function uses :func:`~dezero.backends.cuda.memoize` to cache the
    kernel object, i.e. the resulting kernel object is cached for each argument
    combination and CUDA device.

    The arguments are the same as those for
    :class:`cupy.ElementwiseKernel`, except that the ``name`` argument is
    mandatory.

    """
    check_cuda_available()
    return cupy.ElementwiseKernel(in_params, out_params, operation, name, **kwargs)


@memoize()
def reduce(
    in_params,
    out_params,
    map_expr,
    reduce_expr,
    post_map_expr,
    identity,
    name,
    **kwargs,
):
    """Creates a global reduction kernel function.

    This function uses :func:`~dezero.backends.cuda.memoize` to cache the
    resulting kernel object, i.e. the resulting kernel object is cached for
    each argument combination and CUDA device.

    The arguments are the same as those for
    :class:`cupy.ReductionKernel`, except that the ``name`` argument is
    mandatory.

    """
    check_cuda_available()
    return cupy.ReductionKernel(
        in_params,
        out_params,
        map_expr,
        reduce_expr,
        post_map_expr,
        identity,
        name,
        **kwargs,
    )


@memoize()
def raw(code, name, *args, **kwargs):
    """Creates a raw kernel function.

    This function uses :func:`~dezero.backends.cuda.memoize` to cache the
    resulting kernel object, i.e. the resulting kernel object is cached for
    each argument combination and CUDA device.

    The arguments are the same as those for :class:`cupy.RawKernel`.

    """
    check_cuda_available()
    return cupy.RawKernel(code, name, *args, **kwargs)
