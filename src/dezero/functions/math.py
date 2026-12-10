from dezero import backend
from dezero.core import Function, Variable

__all__ = [
    "cos",
    "exp",
    "sin",
    "square",
]


class Square(Function):
    def forward(self, x):
        y = x**2
        return y

    def backward(self, gy):
        (x,) = self.inputs
        gx = 2.0 * x * gy
        return gx


def square(x: Variable) -> Variable:
    return Square()(x)


class Exp(Function):
    def forward(self, x):
        xp = backend.get_array_module(x)
        y = xp.exp(x)
        return y

    def backward(self, gy):
        (x,) = self.inputs
        gx = exp(x) * gy
        return gx


def exp(x: Variable) -> Variable:
    return Exp()(x)


class Sin(Function):
    def forward(self, x):
        xp = backend.get_array_module(x)
        y = xp.sin(x)
        return y

    def backward(self, gy):
        (x,) = self.inputs
        return gy * cos(x)


def sin(x: Variable) -> Variable:
    return Sin()(x)


class Cos(Function):
    def forward(self, x):
        xp = backend.get_array_module(x)
        y = xp.cos(x)
        return y

    def backward(self, gy):
        (x,) = self.inputs
        return -gy * sin(x)


def cos(x: Variable) -> Variable:
    return Cos()(x)
