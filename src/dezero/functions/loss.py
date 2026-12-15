import numpy as np

from dezero.backend import get_array_module
from dezero.core import Function, Variable
from dezero.typing import NDArray

from .activation import softmax
from .array import broadcast_to, sum_to

__all__ = [
    "mean_squared_error",
    "softmax_cross_entropy",
]


class MeanSquaredError(Function):
    def forward(self, x0: NDArray, x1: NDArray):
        diff = x0 - x1
        N = len(diff) if diff.ndim > 0 else 1
        y = (diff**2).sum() / N
        return y

    def backward(self, gy: Variable):
        x0, x1 = self.inputs
        diff = x0 - x1
        gy = broadcast_to(gy, diff.shape)
        N = len(diff) if diff.ndim > 0 else 1
        gx0 = gy * diff * (2 / N)
        gx1 = -gx0
        if x0.shape != x1.shape:
            gx0 = sum_to(gx0, x0.shape)
            gx1 = sum_to(gx1, x1.shape)

        return gx0, gx1


def mean_squared_error(x0, x1) -> Variable:
    return MeanSquaredError()(x0, x1)


def logsumexp_array(x: NDArray, axis: int | None = 1) -> NDArray:
    r"""

    `logsumexp` = :math:`\log(\sum\exp(\bold{x}))`
    .. math:
        m = \max(\bold{x}) \
        y = m + \log(\sum\exp(\bold{x}-m))
    """
    xp = get_array_module(x)
    m = x.max(axis=axis, keepdims=True)
    x = x - m
    xp.exp(x, out=x)  # > eps
    x = x.sum(axis=axis, keepdims=True)  # > eps
    # x > eps
    xp.log(x, out=x)
    m += x
    return m


class SoftmaxCrossEntropy(Function):
    def forward(self, x: NDArray, t: NDArray):  # type: ignore[override]
        xp = get_array_module(x)
        N = x.shape[0]
        # log(sum(exp(x)))
        t = t.ravel()
        log_sm = logsumexp_array(x, axis=1)
        log_p = x - log_sm
        log_p = log_p[xp.arange(N), t]
        y = -log_p.sum() / np.float32(N)
        return y

    def backward(self, gy: Variable):
        x, t = self.inputs
        N, C = x.shape

        gy *= 1 / N
        y = softmax(x)
        # convert to one-hot
        xp = get_array_module(x)
        t_onehot = xp.eye(C, dtype=y.dtype)[t.data]
        y = (y - t_onehot) * gy
        return y


def softmax_cross_entropy(x, t) -> Variable:
    """
    Args:
        x
        t (integer class label): admit only iterable int, soft target is not supported
    """
    return SoftmaxCrossEntropy()(x, t)
