import numpy as np

import dezero.core as dc
import dezero.utils.array as darray
from dezero.core import Config, Function, Variable
from dezero.typing import NDArray, Shape, ShapeLike, xp

Exp = dc.Exp
Square = dc.Square

Add = dc.Add
Sub = dc.Sub
Mul = dc.Mul
Div = dc.Div
Neg = dc.Neg
Pow = dc.Pow
exp = dc.exp
square = dc.square


class Sin(Function):
    def forward(self, x):
        y = xp.sin(x)
        return y

    def backward(self, gy):
        (x,) = self.inputs
        return gy * cos(x)


class Cos(Function):
    def forward(self, x):
        y = xp.cos(x)
        return y

    def backward(self, gy):
        (x,) = self.inputs
        return -gy * sin(x)


class Tanh(Function):
    def forward(self, x):
        y = xp.tanh(x)
        return y

    def backward(self, gy):
        y_weak = self.outputs[0]
        y = y_weak()
        if y is None:
            raise AssertionError(f"{self} has None output")
        return gy * (1 - y**2)


class Reshape(Function):
    def __init__(self, shape: Shape):
        self.shape = shape

    def forward(self, x):
        self.x_shape = x.shape
        y = xp.reshape(x, self.shape)
        return y

    def backward(self, gy):
        return reshape(gy, self.x_shape)


class Transpose(Function):
    def __init__(self, axes: Shape | None = None):
        self.axes = axes

    def forward(self, x):
        y = xp.transpose(x, self.axes)
        return y

    def backward(self, gy):
        # transpose needs information on x.ndim. however
        if self.axes is None:
            return transpose(gy)
        axes_inv = tuple(xp.argsort(self.axes))
        gx = transpose(gy, axes=axes_inv)
        return gx


class Sum(Function):
    def __init__(self, axis: None | ShapeLike, keepdims: bool):
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, x: NDArray):
        self.x_shape = x.shape
        y = xp.sum(x, axis=self.axis, keepdims=self.keepdims)
        return y

    def backward(self, gy: Variable):
        gy = darray.reshape_for_sum_backward(gy, self.x_shape, self.axis, self.keepdims)
        gx = broadcast_to(gy, self.x_shape)
        return gx


class BroadcastTo(Function):
    def __init__(self, shape: Shape):
        self.shape = shape

    def forward(self, x: NDArray):
        self.x_shape = x.shape
        y = xp.broadcast_to(x, self.shape)
        return y

    def backward(self, gy):
        gx = darray.sum_to(gy, self.x_shape)
        return gx


class SumTo(Function):
    def __init__(self, shape: Shape):
        self.shape = shape

    def forward(self, x: NDArray):
        self.x_shape = x.shape
        y = darray.sum_to(x, self.shape)
        return y

    def backward(self, gy: Variable):
        gx = broadcast_to(gy, self.x_shape)
        return gx


class MatMul(Function):
    def forward(self, x: NDArray, W):
        y = x.dot(W)
        return y

    def backward(self, gy):
        x, W = self.inputs
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        return gx, gW


def sin(x: Variable) -> Variable:
    return Sin()(x)


def cos(x: Variable) -> Variable:
    return Cos()(x)


def tanh(x: Variable) -> Variable:
    return Tanh()(x)


def reshape(x: Variable, shape: int | tuple[int]) -> Variable:
    if x.shape == shape:
        return x
    return Reshape(shape)(x)


def transpose(x: Variable, axes: None | tuple[int] = None) -> Variable:
    return Transpose(axes)(x)


def sum(
    x: Variable | NDArray, axis: None | ShapeLike = None, keepdims: bool = False
) -> Variable:
    return Sum(axis, keepdims)(x)


def broadcast_to(x, shape: Shape) -> Variable:
    return BroadcastTo(shape)(x)


def sum_to(x, shape: Shape) -> Variable:
    """
    Sum of elements in x in the shape of given shape.
    sum function that can be designated returning shape
    """
    return SumTo(shape)(x)


def matmul(x, W) -> Variable:
    return MatMul()(x, W)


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


class Linear(Function):
    def forward(self, x: NDArray, W: NDArray, b=None):
        y = x.dot(W)
        if b is not None:
            y += b
        return y

    def backward(self, gy: Variable):
        x, W, b = (*self.inputs, None) if len(self.inputs) == 2 else self.inputs
        # NOTE: Relies on Variable.backward mapping `create_graph` to
        # `Config.enable_backprop` (same assumption as SiLU.backward).
        if not Config.enable_backprop:
            # create_graph=False: no graph is built, so compute on raw ndarrays
            gx = Variable(gy.data.dot(W.data.T))
            gW = Variable(x.data.T.dot(gy.data))
            if b is None:
                return gx, gW
            return gx, gW, Variable(darray.sum_to(gy.data, b.shape))
        # create_graph=True: use Variable ops so double backprop keeps the graph
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        if b is None:
            return gx, gW
        gb = sum_to(gy, b.shape)
        return gx, gW, gb


def linear(x, W, b=None) -> Variable:
    return Linear()(x, W) if b is None else Linear()(x, W, b)


def sigmoid_array(x: NDArray) -> NDArray:
    return 1 / (1 + xp.exp(-x))


class Sigmoid(Function):
    def forward(self, x: NDArray):
        y = sigmoid_array(x)
        return y

    def backward(self, gy: Variable):
        (y,) = self.outputs
        y = y()
        if y is None:
            raise AssertionError("sigmoid output must not be None")
        gx = gy * (1 - y) * y
        return gx


def sigmoid(x) -> Variable:
    return Sigmoid()(x)


class GetItem(Function):
    def __init__(self, slices):
        self.slices = slices

    def forward(self, x: NDArray):
        y = x[self.slices]
        return y

    def backward(self, gy):
        (x,) = self.inputs
        get_item_grad = GetItemGrad(self.slices, x.shape)
        return get_item_grad(gy)


def get_item(x, slices) -> Variable:
    return GetItem(slices)(x)


class GetItemGrad(Function):
    def __init__(self, slices, in_shape: Shape):
        self.slices = slices
        self.in_shape = in_shape

    def forward(self, gy):
        gx = xp.zeros(self.in_shape, dtype=Config.default_dtype)
        xp.add.at(gx, self.slices, gy)
        return gx

    def backward(self, ggx):
        return get_item(ggx, self.slices)


class Softmax(Function):
    def __init__(self, axis=1):
        self.axis = axis

    def forward(self, x: NDArray):
        y = x - x.max(axis=self.axis, keepdims=True)
        xp.exp(y, out=y)
        y /= xp.sum(y, axis=self.axis, keepdims=True)
        return y

    def backward(self, gy: Variable):
        (y,) = self.outputs
        y = y()
        gx = gy * y
        gx = gx - y * gx.sum(axis=self.axis, keepdims=True)
        return gx


def softmax(x, axis=1):
    return Softmax(axis=axis)(x)


class ReLU(Function):
    def forward(self, x):
        y = xp.maximum(x, 0.0)
        return y

    def backward(self, gy: Variable):
        (x,) = self.inputs
        mask = x.data > 0
        gx = gy * mask
        return gx


def relu(x):
    return ReLU()(x)


def logsumexp_array(x: NDArray, axis: int | None = 1) -> NDArray:
    r"""

    `logsumexp` = :math:`\log(\sum\exp(\bold{x}))`
    .. math:
        m = \max(\bold{x}) \
        y = m + \log(\sum\exp(\bold{x}-m))
    """
    # xp = backend.get_array_module(x)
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
        """
        Args:
            x
            t (integer class label): admit only iterable int, soft target is not supported
        """
        N = x.shape[0]
        # log(sum(exp(x)))
        t = t.ravel()
        log_sm = logsumexp_array(x, axis=1)
        log_p = x - log_sm
        log_p = log_p[np.arange(N), t]
        y = -log_p.sum() / np.float32(N)
        return y

    def backward(self, gy: Variable):
        x, t = self.inputs
        N, C = x.shape

        gy *= 1 / N
        y = softmax(x)
        # convert to one-hot
        t_onehot = np.eye(C, dtype=t.dtype)[t.data]
        y = (y - t_onehot) * gy
        return y


def softmax_cross_entropy(x, t) -> Variable:
    return SoftmaxCrossEntropy()(x, t)


class SiLU(Function):
    def forward(self, x: NDArray):
        self.sig = sigmoid_array(x)
        return x * self.sig

    def backward(self, gy):
        # NOTE: This branch relies on the implementation of `Variable.backward`,
        # which wraps `f.backward(*gys)` in
        # `using_config("enable_backprop", create_graph)`.
        # Inside backward, `Config.enable_backprop` therefore acts as a proxy
        # for `create_graph`. If that mapping changes (e.g. `create_graph` is
        # stored in a separate Config field), update this condition as well.
        if not Config.enable_backprop:
            # No graph is built, so raw ndarray math is safe and fast
            # create_graph=False: no graph is built, so raw ndarray math is safe
            x = self.inputs[0].data
            sig = self.sig
            return gy * (sig * (1 + x * (1 - sig)))
        # create_graph=True: keep the path to x via Variable ops
        # create_graph=True: use Variable ops so the path to x is kept for
        # double backprop
        (x,) = self.inputs
        s = sigmoid(x)
        return gy * (s * (1 + x * (1 - s)))


def silu(x):
    return SiLU()(x)
