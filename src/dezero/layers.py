import weakref
from abc import ABC
from collections.abc import Generator, Sequence
from typing import Any, override

import dezero.functions as F
from dezero.core import Parameter, Variable, VariableLike, as_variables
from dezero.typing import NDArray, xp


class Layer(ABC):
    """Base class for constructing layers.

    A layer wraps a computation (``forward``) and keeps track of the
    ``Parameter`` objects and child ``Layer`` objects assigned as its
    attributes, so that all parameters can be collected recursively.

    Attributes:
        inputs: Weak references to the input variables of the last call.
        outputs: Weak references to the output variables of the last call.
    """

    inputs: tuple[weakref.ReferenceType[Variable], ...]
    outputs: tuple[weakref.ReferenceType[Variable], ...]

    def __init__(self):
        """Initializes the registry of parameter and sub-layer names."""
        self._params: set[str] = set()

    @override
    def __setattr__(self, name: str, value: Any, /) -> None:
        """Sets an attribute and registers it if it is a Parameter or Layer.

        Args:
            name: Name of the attribute.
            value: Value to assign. If it is a ``Parameter`` or a ``Layer``,
                its name is recorded so that ``params`` can find it later.
        """
        if isinstance(value, (Parameter, Layer)):
            self._params.add(name)
        super().__setattr__(name, value)

    def __call__(self, *inputs: VariableLike):
        """Applies the layer to the given inputs.

        Inputs are converted to ``Variable`` objects, passed to ``forward``,
        and weak references to the inputs and outputs are stored.

        Args:
            *inputs: Input variables or arrays.

        Returns:
            A single ``Variable`` if ``forward`` produced one output,
            otherwise a tuple of ``Variable`` objects.

        Raises:
            AssertionError: If ``forward`` returned no outputs.
        """
        inputs = tuple(as_variables(*inputs))
        ys = self.forward(*inputs)
        if not isinstance(ys, Sequence):
            ys = (ys,)
        outputs: tuple[Variable, ...] = tuple(as_variables(*ys))
        self.inputs = tuple(weakref.ref(input) for input in inputs)
        self.outputs = tuple(weakref.ref(output) for output in outputs)
        if len(outputs) == 0:
            raise AssertionError("Expected code to be unreachable")

        return outputs if len(outputs) > 1 else outputs[0]

    def forward(self, *inputs: VariableLike) -> Any:
        """Defines the forward computation of the layer.

        Subclasses should override this method.

        Args:
            *inputs: Input variables or arrays.

        Returns:
            The output variable(s) of the layer.
        """
        ...

    def params(self) -> Generator[Parameter]:
        """Yields all parameters of this layer, including those of sub-layers.

        Yields:
            Each ``Parameter`` owned by this layer or, recursively, by any
            child ``Layer``.
        """
        for name in self._params:
            obj = self.__dict__[name]

            if isinstance(obj, Layer):
                yield from obj.params()
            else:
                yield obj

    def cleargrads(self):
        for param in self.params():
            param.cleargrad()


class Linear(Layer):
    def __init__(
        self, out_size: int, in_size: int | None = None, nobias=False, dtype=xp.float32
    ):
        """Initializes the linear layer.

        Args:
            out_size: Number of output features.
            in_size: Number of input features. If ``None``, it is inferred
                from the first input passed to ``forward``.
            nobias: If ``True``, no bias parameter is created.
            dtype: Data type of the parameters.
        """
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size
        self.dtype = dtype
        self.w: Parameter | None = None
        self.b: Parameter | None = (
            None if nobias else Parameter(xp.zeros(out_size, dtype=dtype), name="b")
        )

    def _init_W(self):
        """Initializes the weight parameter with LeCun normal initialization.

        Weights are drawn from a normal distribution scaled by
        ``sqrt(1 / in_size)``.

        Reference:
            LeCun, Y., Bottou, L., Orr, G. B., & Müller, K. R. (2002). Efficient backprop. In Neural networks: Tricks of the trade (pp. 9-50). Berlin, Heidelberg: Springer Berlin Heidelberg.
        """
        In, Out = self.in_size, self.out_size
        assert In is not None and Out is not None
        # https://cseweb.ucsd.edu/classes/wi08/cse253/Handouts/lecun-98b.pdf
        weight = xp.sqrt(
            1 / In, dtype=self.dtype
        )  # assign dtype=self.dtype since np.sqrt returns default np.float64
        W_data = weight * xp.random.randn(In, Out).astype(self.dtype)
        self.w = Parameter(W_data, name="W")

    def forward(self, x: Variable | NDArray):
        """Initializes the MLP.

        Args:
            fc_output_sizes: Output size of each fully connected layer, in
                order. The last value is the size of the model output.
            activation: Activation function applied between layers.
        """
        """Computes the affine transformation of the input.

        If the weight has not been initialized yet, ``in_size`` is inferred
        from ``x.shape[1]`` and the weight is created.

        Args:
            x: Input of shape ``(batch_size, in_size)``.

        Returns:
            A ``Variable`` of shape ``(batch_size, out_size)``.

        Raises:
            ValueError: If ``x`` has fewer than 2 dimensions.
        """
        if x.ndim < 2:
            raise ValueError(f"x.ndim={x.ndim}, x must have at least 2 dimensions")
        if self.w is None:
            in_size = x.shape[1]
            self.in_size = in_size
            self._init_W()

        y = F.linear(x, self.w, self.b)
        return y
