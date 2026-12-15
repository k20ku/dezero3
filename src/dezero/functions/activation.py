from dezero.backend import get_array_module
from dezero.core import Config, Function, Variable
from dezero.typing import NDArray

__all__ = [
    "relu",
    "sigmoid",
    "sigmoid_array",
    "silu",
    "softmax",
    "tanh",
]


class Tanh(Function):
    def forward(self, x):
        xp = get_array_module(x)
        y = xp.tanh(x)
        return y

    def backward(self, gy):
        y_weak = self.outputs[0]
        y = y_weak()
        if y is None:
            raise AssertionError(f"{self} has None output")
        return gy * (1 - y**2)


def tanh(x: Variable) -> Variable:
    return Tanh()(x)


def sigmoid_array(x: NDArray) -> NDArray:
    r"""
    - `x >= 0`: `1 / (1 + exp(-x))`
    - `x < 0`: `exp(x) / (1 + exp(x))`
    """
    xp = get_array_module(x)
    z = xp.abs(x)
    xp.negative(z, out=z)
    xp.exp(z, out=z)
    y = xp.where(x >= 0, 1.0, z)
    z += 1
    y /= z
    return y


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


class ReLU(Function):
    def forward(self, x):
        xp = get_array_module(x)
        y = xp.maximum(x, 0.0)
        return y

    def backward(self, gy: Variable):
        (x,) = self.inputs
        mask = x.data > 0
        gx = gy * mask
        return gx


def relu(x):
    return ReLU()(x)


class Softmax(Function):
    def __init__(self, axis=1):
        self.axis = axis

    def forward(self, x: NDArray):
        xp = get_array_module(x)
        y = x - x.max(axis=self.axis, keepdims=True)
        xp.exp(y, out=y)
        y /= y.sum(axis=self.axis, keepdims=True)
        return y

    def backward(self, gy: Variable):
        (y,) = self.outputs
        y = y()
        gx = gy * y
        gx = gx - y * gx.sum(axis=self.axis, keepdims=True)
        return gx


def softmax(x, axis=1) -> Variable:
    return Softmax(axis=axis)(x)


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
