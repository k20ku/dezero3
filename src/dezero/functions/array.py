from collections.abc import Sequence
from typing import overload

import numpy as np

from dezero.backend import get_array_module
from dezero.core import Config, Function, Variable
from dezero.typing import NDArray, Shape, ShapeLike

__all__ = [
    "broadcast_to",
    "get_item",
    "matmul",
    "reshape",
    "sum",
    "sum_to",
    "sum_to_array",
    "transpose",
]


class Reshape(Function):
    def __init__(self, shape: Shape):
        self.shape = shape

    def forward(self, x):
        self.x_shape = x.shape
        y = x.reshape(self.shape)
        return y

    def backward(self, gy):
        return reshape(gy, self.x_shape)


def reshape(x: Variable, shape: int | tuple[int]) -> Variable:
    if x.shape == shape:
        return x
    return Reshape(shape)(x)


class Transpose(Function):
    def __init__(self, axes: Shape | None = None):
        self.axes = axes

    def forward(self, x):
        y = x.transpose(self.axes)
        return y

    def backward(self, gy):
        # transpose needs information on x.ndim. however
        if self.axes is None:
            return transpose(gy)
        axes_inv = tuple(np.argsort(self.axes))  # pyright: ignore[reportUnknownMemberType]
        gx = transpose(gy, axes=axes_inv)
        return gx


def transpose(x: Variable, axes: None | tuple[int] = None) -> Variable:
    return Transpose(axes)(x)


@overload
def _reshape_for_sum_backward(
    gy: NDArray, x_shape: Shape, axis, keepdims: bool
) -> NDArray: ...
@overload
def _reshape_for_sum_backward(
    gy: Variable, x_shape: Shape, axis, keepdims: bool
) -> Variable: ...
def _reshape_for_sum_backward(
    gy: NDArray | Variable, x_shape: Shape, axis: None | ShapeLike, keepdims: bool
):
    """Reshape for compute gradient appropriately for dezero.functions.sum's backward.

    Args:
        gy (NDArray | Variable): Gradient variable from the output by backprop.
        x_shape (tuple): Shape used at sum function's forward.
        axis (None or int or tuple of ints): Axis used at sum function's
            forward.
        keepdims (bool): Keepdims used at sum function's forward.

    Returns:
        NDArray | Variable: reshaped gradient variable for gradient appropriately for dezero.functions.sum's backward
    """
    ndim = len(x_shape)
    if axis is None:
        sequenced_axis = None
    elif isinstance(axis, Sequence):
        sequenced_axis = axis
    else:
        sequenced_axis = (axis,)

    if not (ndim == 0 or sequenced_axis is None or keepdims):
        # ex) ndim = 4, axis = (-1, -3)
        actual_axis = [int(a) if int(a) >= 0 else int(a) + ndim for a in sequenced_axis]
        shape = list(gy.shape)
        for a in sorted(actual_axis):
            shape.insert(a, 1)
        shape = tuple(s for s in shape)
    else:
        shape = gy.shape

    return gy.reshape(shape)


class Sum(Function):
    def __init__(self, axis: None | ShapeLike, keepdims: bool):
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, x: NDArray):
        self.x_shape = x.shape
        y = x.sum(axis=self.axis, keepdims=self.keepdims)
        return y

    def backward(self, gy: Variable):
        gy = _reshape_for_sum_backward(gy, self.x_shape, self.axis, self.keepdims)
        gx = broadcast_to(gy, self.x_shape)
        return gx


def sum(
    x: Variable | NDArray, axis: None | ShapeLike = None, keepdims: bool = False
) -> Variable:
    return Sum(axis, keepdims)(x)


class BroadcastTo(Function):
    def __init__(self, shape: Shape):
        self.shape = shape

    def forward(self, x: NDArray):
        self.x_shape = x.shape
        xp = get_array_module(x)
        y = xp.broadcast_to(x, self.shape)
        return y

    def backward(self, gy):
        gx = sum_to(gy, self.x_shape)
        return gx


def broadcast_to(x, shape: Shape) -> Variable:
    return BroadcastTo(shape)(x)


def sum_to_array(x: NDArray, shape: Shape) -> NDArray:
    """
    original: https://github.com/chainer/chainer/blob/v7.8.1/chainer/utils/array.py
    """
    if x.shape == shape:
        return x

    ndim = len(shape)
    lead = x.ndim - ndim
    lead_axis = tuple(range(lead))
    axis = tuple([i + lead for i, sx in enumerate(shape) if sx == 1])
    y: NDArray = x.sum(lead_axis + axis, keepdims=True)
    if lead > 0:
        y = y.squeeze(lead_axis)

    return y


class SumTo(Function):
    def __init__(self, shape: Shape):
        self.shape = shape

    def forward(self, x: NDArray):
        self.x_shape = x.shape
        y = sum_to_array(x, self.shape)
        return y

    def backward(self, gy: Variable):
        gx = broadcast_to(gy, self.x_shape)
        return gx


@overload
def sum_to(x: NDArray, shape: Shape) -> Variable: ...
@overload
def sum_to(x: Variable, shape: Shape) -> Variable: ...
def sum_to(x: NDArray | Variable, shape: Shape) -> Variable:
    """
    Sum of elements in x in the shape of given shape.
    sum function that can be designated returning shape
    """
    return SumTo(shape)(x)


class MatMul(Function):
    def forward(self, x: NDArray, W: NDArray):
        y = x.dot(W)
        return y

    def backward(self, gy):
        x, W = self.inputs
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        return gx, gW


def matmul(x, W) -> Variable:
    return MatMul()(x, W)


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
        xp = get_array_module(gy)
        gx = xp.zeros(self.in_shape, dtype=Config.default_dtype)
        xp.add.at(gx, self.slices, gy)
        return gx

    def backward(self, ggx):
        return get_item(ggx, self.slices)
