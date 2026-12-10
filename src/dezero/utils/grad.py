from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

from dezero.backend import get_array_module
from dezero.core import Variable, as_variable, asarray
from dezero.typing import NDArray

Variable_T = TypeVar("Variable_T", bound=Variable)


def numerical_grad(
    f: Callable[..., Variable],
    x: NDArray | Variable,
    *args: Any,
    eps: float = 1e-5,
    enable5p=False,
    **kwargs: Any,
) -> NDArray:
    """Computes numerical gradient by finite differences.

        Args:
            f (callable): A function which gets `Variable`s and returns `Variable`s.
            x (`ndarray` or `dezero.Variable`): A target `Variable` for computing
                the gradient.
            *args: If `f` needs variables except `x`, you can specify with this
                argument.,
            eps (float): The diff
            enable5p (bool): enable five-point stencil
            **kwargs: If `f` needs keyword variables, you can specify with this
                argument.

        Returns:
            `NDarray`: Gradient.


        ## Example

        ```
        x = as_variable(x)
        x.data = x.data.astype(np.float64)
        num_grad = numerical_grad(f, x, *args, **kwargs)
        y = f(x, *args, **kwargs)
        y.backward()
        assert x.grad is not None
        bp_grad = x.grad

        assert bp_grad.shape == num_grad.shape
        res = array_allclose(num_grad, bp_grad, atol=atol, rtol=rtol)
        ```

        ## Details
        Original implementation is
    https://github.com/oreilly-japan/deep-learning-from-scratch-3/blob/b5f3cf12a9e4ed84fc97b57bf41a25610d69c9e5/dezero/utils.py#L234

    """

    x: NDArray = asarray(x, dtype=np.float64)

    # `f` of `_numerical_grad_nd` is NDArray to NDArray func,
    # but this func's `f` is Variable to Variable (because we observe auto-grad!).
    # so translation is needed. And fnd is that.
    def fnd(xdata: NDArray, *args, **kwargs) -> NDArray:
        y: Variable = f(as_variable(xdata), *args, **kwargs)
        return y.data

    if enable5p:
        grad = _numerical_grad_nd_5pstencil(fnd, x, eps=eps, *args, **kwargs)
        return grad

    grad = _numerical_grad_nd(fnd, x, eps=eps, *args, **kwargs)
    return grad


def _numerical_grad_nd(
    f: Callable[..., NDArray],
    x: NDArray,
    *args: Any,
    eps: float = 1e-5,
    **kwargs: Any,
) -> NDArray:
    x = np.astype(x, np.float64, copy=True)
    grad = np.zeros_like(x)
    # Use ndindex to iterate over all elements in x.
    # It is very desiable to be this func implemented as
    # `simple_grad = lambda f, x: (f(x + eps) - f(x - eps))/ (2 * eps)`
    # However this does not count where x[idx0] and x[idx1] interacts,
    # such as reshape and sum.
    # Numerical grad of each element can be calculated as total differences
    # resulted from that element's aviation divided by that element's aviation.
    for idx in np.ndindex(x.shape):
        tmp_x = x[idx]

        x[idx] = tmp_x + eps  # x+e
        y1 = f(x, *args, **kwargs).copy()  # f(x+e)

        x[idx] = tmp_x - eps
        y0 = f(x, *args, **kwargs).copy()

        # total diffs resulted by eps diff of x[idx]
        diff = np.sum(y1 - y0)
        grad[idx] = diff / (2 * eps)

        x[idx] = tmp_x

    return grad


def _numerical_grad_nd_5pstencil(
    f: Callable[..., NDArray],
    x: NDArray,
    *args: Any,
    eps: float = 1e-5,
    **kwargs: Any,
) -> NDArray:
    """
    https://en.wikipedia.org/wiki/Five-point_stencil
    """
    x = np.astype(x, np.float64, copy=True)
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        tmp_x = x[idx]

        x[idx] = tmp_x + eps  # x+e
        y4 = f(x, *args, **kwargs).copy()  # f(x+e)

        x[idx] = tmp_x - eps
        y3 = f(x, *args, **kwargs).copy()

        x[idx] = tmp_x + 2 * eps  # x+e
        y2 = f(x, *args, **kwargs).copy()  # f(x+e)

        x[idx] = tmp_x - 2 * eps
        y1 = f(x, *args, **kwargs).copy()

        # total diffs resulted by eps diff of x[idx]
        diff = np.sum(8 * (y4 - y3) - (y2 - y1))
        grad[idx] = diff / (12 * eps)

        x[idx] = tmp_x

    return grad


def dn(
    f: Callable[..., Variable], x: Variable, *args: Any, n: int = 1, **kwargs: Any
) -> Variable:
    """Compute the n-th order derivative of a function at a given point.

    The function ``f`` is evaluated at ``x``, and backpropagation is applied
    repeatedly with ``create_graph=True`` so that the gradient itself remains
    differentiable. After ``n`` backward passes, the n-th derivative of
    ``f`` with respect to ``x`` is returned.

    Args:
        f: A differentiable function that takes a ``Variable`` as its first
            argument and returns a ``Variable``.
        x: The input ``Variable`` at which the derivative is evaluated.
        *args: Additional positional arguments passed to ``f``.
        n: The order of the derivative. Must be a positive integer to
            compute a derivative. Defaults to 1.
        **kwargs: Additional keyword arguments passed to ``f``.

    Returns:
        A ``Variable`` holding the n-th derivative of ``f`` at ``x``.
        If the derivative is not connected to ``x`` (for example, ``f`` is
        constant or becomes constant after differentiation), a zero-filled
        ``Variable`` with the same shape as ``x`` is returned. If ``n <= 0``,
        ``x`` itself is returned.

    Note:
        This function has side effects on ``x``: ``x.grad`` is overwritten
        during the computation, and after the call it holds the n-th
        derivative. Call ``x.cleargrad()`` before reusing ``x`` in another
        computation.

    Example:
        Differentiate :math:`y = x^4 - 2x^2` at :math:`x = 2`.

        >>> import numpy as np
        >>> def f(x):
        ...     return x ** 4 - 2 * x ** 2
        >>> x = Variable(np.array(2.0))
        >>> dn(f, x, n=1).data  # 4x^3 - 4x
        24.0
        >>> x.cleargrad()
        >>> dn(f, x, n=2).data  # 12x^2 - 4
        44.0
        >>> x.cleargrad()
        >>> dn(f, x, n=3).data  # 24x
        48.0

        Extra arguments are forwarded to ``f``:

        >>> def g(x, a, b=0.0):
        ...     return a * x ** 2 + b
        >>> x = Variable(np.array(3.0))
        >>> dn(g, x, 5.0, n=2, b=1.0).data  # 2a
        10.0
    """

    y = f(x, *args, **kwargs)
    y.name = "y"
    if n <= 0:
        return x
    y.backward(create_graph=True)
    for step in range(n - 1):
        if x.grad is None:
            break
        gx = x.grad
        x.cleargrad()
        gx.backward(create_graph=True)

    gx = x.grad
    if gx is None:
        xp = get_array_module(x.data)
        gx = Variable(xp.zeros_like(x.data))

    gx.name = f"g^({n})x"

    return gx
