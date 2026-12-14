from __future__ import annotations

import contextlib
import heapq
import weakref
from abc import ABC
from collections.abc import Generator, Sequence
from itertools import count
from typing import Any, SupportsIndex, overload, override

import numpy as np

from dezero import backend
from dezero.backends import cuda
from dezero.cuda import to_cpu, to_gpu
from dezero.typing import NDArray, Shape, ShapeLike

type VariableLike = Variable | NDArray


class Config:
    enable_backprop = True
    detect_anomaly = False
    default_dtype = np.float32  # == cp.float32


def _infer_dtype(x: Any) -> Any:
    # Keep the dtype of existing arrays/scalars, otherwise use the default.
    if isinstance(x, (cuda.ndarray, np.ndarray, np.generic)):
        return x.dtype
    return Config.default_dtype


# Helper
def asarray(x: Any, dtype=None, xp=None) -> NDArray:
    """
    Args:
        x: A value tranformed into NDArray. This does not create new NDArray if x is NDArray or Variable
    Returns:
        NDArray which Variable can hold.
    Raises:
        ValueError: x contains infs or NaNs.
        TypeError: x's dtype is not subtype of np.number
    """
    if isinstance(x, Variable):
        x = x.data
    # Fast path: already a valid array of the requested dtype.
    if (
        not Config.detect_anomaly
        and isinstance(x, (np.ndarray, cuda.ndarray))
        and (dtype is None or x.dtype == dtype)
        and x.dtype.kind in "fiucb"
    ):
        return x
    if xp is None:
        xp = backend.get_array_module(x)
    if dtype is None:
        dtype = _infer_dtype(x)

    arr: Any
    if Config.detect_anomaly:
        try:
            arr = xp.asarray_chkfinite(x)
        except ValueError:
            raise ValueError("array must not contain infs or NaNs") from None
    else:
        arr = xp.asarray(x)
    # "fiucb" = float, int, uint, complex, bool (same set as the fast path).
    if arr.dtype.kind not in "fiucb":
        raise TypeError(
            f"{arr.dtype} is not allowed. Only numeric or bool dtypes are allowed."
        )
    return arr.astype(dtype, copy=False)  # type: ignore[no-any-return]


def to_str(obj) -> str:
    fields = []
    for key, val in vars(obj).items():
        val_repr = repr(val)
        fields.append(f"{key}={val_repr}")
    fields_str = ", ".join(fields)
    return f"{type(obj)}{{{fields_str}}}"


@contextlib.contextmanager
def using_config(name: str, value):
    try:
        old_value = getattr(Config, name)
    except AttributeError as e:
        raise RuntimeError(f"failed to change config name {name!r}") from e
    else:
        try:
            setattr(Config, name, value)
            yield
        finally:
            setattr(Config, name, old_value)


def no_grad():
    """
    Example:
    ```
    with no_grad():
        x = Variable(2.0)
        y = square(x)
    ```
    """
    return using_config("enable_backprop", False)


def outputs_grad(f: Function) -> list[Variable]:
    grads: list[Variable] = []
    for output in f.outputs:
        output = output()
        if output is None:
            raise AssertionError("Function output should not contain None")
        if output.grad is None:
            raise AssertionError(
                "Function outputs should not contain None grad when backwarding"
            )
        grads.append(output.grad)

    return grads


# Variable
class Variable:
    """
    aaaaa
    """

    # sets enough high priority so that `NDArray [operator] Variable`
    # calls not the operator overriden by the NDArray but Variable.
    __array_priority__: int = 200

    def __init__(self, data: Any, name: str | None = None, dtype=None, xp=None):
        self.data: NDArray = asarray(data, dtype=dtype, xp=xp)
        self.grad: Variable | None = None
        self.creator: Function | None = None
        self.generation: int = 0
        self.name: str | None = name

    def set_creater(self, func: Function | None):
        self.creator = func
        # creator's successer variable (this) is new generation
        self.generation = func.generation + 1 if func is not None else 0

    def backward(self, retain_grad: bool = False, create_graph: bool = False):
        # Complexity should exist somewhere. Choose where.
        # Hence, choose here.
        if self.grad is None:
            xp = backend.get_array_module(self.data)
            self.grad = Variable(xp.ones_like(self.data, dtype=Config.default_dtype))
        # graph contains only one Variable node
        # creator
        if self.creator is None:
            return
        # func priority queue (never contain None!)
        # (generation, count, Function)
        funcs: list[tuple[int, int, Function]] = []
        # 二重登録を防ぐため
        seen_funcs = set["Function"]()
        counter = count()  # to avoid heapq starting to compare Function and Function
        # when both two Functions are of the generation.

        def push_func(f: Function):
            # avoid repeated backward
            if f not in seen_funcs:
                # set -generation as a key and value is f
                heapq.heappush(funcs, (-f.generation, next(counter), f))
                seen_funcs.add(f)

        def pop_func() -> Function:
            # heappop pops smallest key element with O(log(n)) time.
            # We registered function's key as -f.generation,
            # so we can retrive a function with smallest -generation i.e. maximum generation
            _, _, f = heapq.heappop(funcs)
            return f

        push_func(self.creator)
        while funcs:
            f = pop_func()

            gys = outputs_grad(f)
            # backward and x.grad + gx create graph.
            with using_config("enable_backprop", create_graph):
                gxs = f.backward(*gys)
                if not isinstance(gxs, tuple):
                    gxs = (gxs,)
                for x, gx in zip(f.inputs, gxs):
                    if x.grad is None:  # when backward not yet computed
                        x.grad = gx
                    else:
                        # copy to avoid overwrite
                        # (if you give this x.grad as View to another Variable such as Reshape)
                        x.grad = x.grad + gx
                        # z = f(y0(x), y1(x)) -> dz/dz = df/dy0 * dy0/x + df/dy1 * dy1/x
                    if x.creator:
                        # funcs never contains None!
                        push_func(x.creator)

            # all path node drops the grad
            if not retain_grad:
                for y_weak in f.outputs:
                    y = y_weak()
                    if y is not None:
                        y.grad = None

    def cleargrad(self):
        self.grad = None

    @property
    def shape(self) -> Shape:
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    def __len__(self):
        return self.data.__len__()

    @override
    def __repr__(self):
        data_repr = repr(self.data).replace("\n", "\n" + " " * 9)
        grad: Variable | None = self.grad
        grad_repr = object.__repr__(grad) if grad is not None else repr(None)
        fields = []
        for key, val in vars(self).items():
            if key in ("data", "grad"):
                continue
            val_repr = repr(val)
            fields.append(f"{key}={val_repr}")
        fields_str = ",\n    ".join(fields)
        return f"""{type(self)}{{
    data={data_repr},
    grad={grad_repr},
    {fields_str}
    backend={backend.get_array_module(self.data).__name__}
}}"""

    def to_cpu(self):
        self.data = to_cpu(self.data)
        if self.grad:
            self.grad.data = to_cpu(self.grad.data)

    def to_gpu(self):
        self.data = to_gpu(self.data)
        if self.grad:
            self.grad.data = to_gpu(self.grad.data)

    def __add__(self, other: Any):
        return add(self, other)

    def __radd__(self, other: Any):
        return add(self, other)

    def __mul__(self, other: Any):
        return mul(self, other)

    def __rmul__(self, other: Any):
        return mul(self, other)

    def __neg__(self):
        return neg(self)

    def __sub__(self, other: Any):
        return sub(self, other)

    def __rsub__(self, other: Any):
        return rsub(self, other)

    def __truediv__(self, other: Any):
        return div(self, other)

    def __rtruediv__(self, other: Any):
        return rdiv(self, other)

    def __pow__(self, c: Any):
        return pow(self, c)

    def __getitem__(self, slices):
        from dezero.functions import get_item

        return get_item(self, slices)

    @overload
    def reshape(self, shape: ShapeLike | None, /) -> Variable: ...
    @overload
    def reshape(self, /, *shape: SupportsIndex) -> Variable: ...
    def reshape(self, *shape: Any):
        import dezero.functions as F

        if len(shape) == 1 and isinstance(shape, Sequence):
            shape = shape[0]

        return F.reshape(self, shape)

    @overload
    def transpose(self, axes: ShapeLike | None, /) -> Variable: ...
    @overload
    def transpose(self, /, *axes: SupportsIndex) -> Variable: ...
    def transpose(self, *axes: Any):
        import dezero.functions as F

        if len(axes) == 1 and isinstance(axes, Sequence):
            axes = axes[0]
        if axes == ():
            return F.transpose(self)
        return F.transpose(self, axes)

    @property
    def T(self):
        return self.transpose()

    def sum(self, axis: None | ShapeLike = None, keepdims: bool = False) -> Variable:
        import dezero.functions as F

        return F.sum(self, axis, keepdims)


def as_variable_like(x1: Any, ref: Variable) -> Variable:
    """Convert ``x1`` to a Variable on the same device as ``ref``.

    Used by binary operators so that a Python constant is created directly
    as a NumPy or CuPy array matching ``ref`` (no CPU-then-transfer step).

    Args:
        x1: Value to convert (scalar, list, array, or Variable).
        ref: Reference Variable that decides NumPy or CuPy.

    Returns:
        ``x1`` unchanged if it is already a Variable, otherwise a new
        Variable on the same device as ``ref``.

    Example:
        >>> ref = Variable(np.array([1.0, 2.0]))
        >>> type(as_variable_like(3, ref=ref).data).__name__
        'numpy.ndarray'
    """
    if isinstance(x1, Variable):
        return x1
    xp = cuda.cupy if cuda.available and isinstance(ref.data, cuda.cupy.ndarray) else np
    return Variable(x1, xp=xp)


def as_variable(obj: Any, name: str | None = None, dtype=None) -> Variable:
    if isinstance(obj, Variable):
        if name is not None and obj.name is None:
            obj.name = name
        return obj
    return Variable(obj, name=name, dtype=dtype)


def as_variables(*objs: Any, dtype=None) -> Generator[Variable]:
    """
    Cautious:
        Be careful when passing a `Generator` around using `*args`;
        since `Generator` is single-use,
        they get consumed, which can lead to unintended bugs.
        Get generators consumed by `tuple(generator)` to use with `*args`.
    """
    for obj in objs:
        yield as_variable(obj, dtype=dtype)


# Abstract Function
class Function(ABC):
    """
    Base Function that represents Variables to Variables function.

    For Users of this class:
        forward: NDArrays -> NDArray
        backward: Variables -> Variable
    """

    inputs: list[Variable]
    outputs: list[weakref.ReferenceType[Variable]]
    generation: int

    def __call__(self, *inputs: Variable | NDArray):
        """
        Args:
            inputs: Variables or NDArray or array-like

        Returns:
            Variable if the function returns single output, else returns tuple of Variable

        Intentionally weakly typed because its return type depends on the runtime subclass implementation.
        Public APIs recover precise types with cast or wrapper functions.
        """
        inputs: list[Variable] = [
            x if isinstance(x, Variable) else Variable(x) for x in inputs
        ]
        xs = [input.data for input in inputs]
        ys = self.forward(*xs)

        if not isinstance(ys, tuple):
            ys = (ys,)

        outputs: list[Variable] = [Variable(y) for y in ys]

        # processes for backprop
        if Config.enable_backprop:
            # maximum generation of inputs is the same as function's generation
            self.generation = max([x.generation for x in inputs])
            # make each output to memorize this as the parent
            for output in outputs:
                output.set_creater(self)

            self.inputs = inputs  # memorize input variable for backprop
            self.outputs = [
                weakref.ref(output) for output in outputs
            ]  # momorize output variable

        if len(outputs) == 0:
            raise AssertionError("Expected code to be unreachable")

        return outputs if len(outputs) > 1 else outputs[0]

    def __str__(self):
        return to_str(self)

    @overload
    def forward(self, x) -> Any: ...

    """
    Foward is not strictly typed for the users's flexiblity of Function subclass
    Prefer users to returns NDArray or list of NDarrays not None.
    """

    def backward(self, gy) -> Any: ...


class Add(Function):
    def forward(self, x0: NDArray, x1: NDArray):
        self.x0_shape = x0.shape
        self.x1_shape = x1.shape
        y = x0 + x1
        return y

    def backward(self, gy):
        gx0 = gy
        gx1 = gy
        if self.x0_shape != self.x1_shape:
            import dezero.functions as F

            gx0 = F.sum_to(gx0, self.x0_shape)
            gx1 = F.sum_to(gx1, self.x1_shape)
        return gx0, gx1


class Mul(Function):
    def forward(self, x0, x1):
        y = x0 * x1
        return y

    def backward(self, gy: Variable):
        x0, x1 = self.inputs
        # y = x0 * x1 => dy/dx0 = x1, dy/dx1 = x0
        gx0 = gy * x1
        gx1 = gy * x0
        if x0.shape != x1.shape:
            import dezero.functions as F

            gx0 = F.sum_to(gx0, x0.shape)
            gx1 = F.sum_to(gx1, x1.shape)

        return gx0, gx1


class Neg(Function):
    def forward(self, x):
        return -x

    def backward(self, gy):
        return -gy


class Sub(Function):
    def forward(self, x0: NDArray, x1: NDArray):
        self.x0_shape = x0.shape
        self.x1_shape = x1.shape
        return x0 - x1

    def backward(self, gy: Variable):
        gx0 = gy
        gx1 = -gy
        if self.x0_shape != self.x1_shape:
            import dezero.functions as F

            gx0 = F.sum_to(gx0, self.x0_shape)
            gx1 = F.sum_to(gx1, self.x1_shape)

        return gx0, gx1


class Div(Function):
    def forward(self, x0, x1):
        y = x0 / x1
        return y

    def backward(self, gy):
        x0, x1 = self.inputs
        gx0 = gy / x1
        gx1 = gy * (-x0 / x1**2)
        if x0.shape != x1.shape:
            import dezero.functions as F

            gx0 = F.sum_to(gx0, x0.shape)
            gx1 = F.sum_to(gx1, x1.shape)
        return gx0, gx1


class Pow(Function):
    def __init__(self, c):
        self.c = c

    def forward(self, x):
        return x**self.c

    def backward(self, gy):
        # y = x ** c, dy/dx = c * x**(c-1)
        (x,) = self.inputs
        c = self.c
        return c * x ** (c - 1) * gy


def add(x0: Variable, x1: Any) -> Variable:
    x1 = as_variable_like(x1, ref=x0)
    return Add()(x0, x1)


def sub(x0: Variable, x1: Any) -> Variable:
    x1 = as_variable_like(x1, ref=x0)
    return Sub()(x0, x1)


def rsub(x0: Variable, x1: Any) -> Variable:
    """
    rsub(x, y) = y - x
    """
    x1 = as_variable_like(x1, ref=x0)
    return Sub()(x1, x0)


def mul(x0: Variable, x1: Any) -> Variable:
    x1 = as_variable_like(x1, ref=x0)
    return Mul()(x0, x1)


def neg(x: Variable) -> Variable:
    return Neg()(x)


def div(x0: Variable, x1: Any) -> Variable:
    x1 = as_variable_like(x1, ref=x0)
    return Div()(x0, x1)


def rdiv(x0: Variable, x1: Any) -> Variable:
    x1 = as_variable_like(x1, ref=x0)
    return Div()(x1, x0)


def pow(x: Variable, c: Any) -> Variable:
    return Pow(c)(x)


class Parameter(Variable):
    pass
