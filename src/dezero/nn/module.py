import weakref
from abc import ABC
from collections.abc import Generator, Sequence
from typing import Any, override

from dezero.core import Parameter, Variable, VariableLike, as_variable
from dezero.typing import NDArray


class Module(ABC):
    """Base class for constructing module.

    A module wraps a computation (``forward``) and keeps track of the
    ``Parameter`` objects and child ``Module`` objects assigned as its
    attributes, so that all parameters can be collected recursively.

    Attributes:
        inputs: Weak references to the input variables of the last call.
        outputs: Weak references to the output variables of the last call.
    """

    inputs: list[weakref.ReferenceType[Variable]]
    outputs: list[weakref.ReferenceType[Variable]]

    def __init__(self):
        """Initializes the registry of parameter and sub-layer names."""
        self._params: dict[str, Parameter] = {}
        self._modules: dict[str, Module] = {}
        # name -> array that is not trained but must follow the device
        # (e.g. running mean of BatchNorm). Like torch's `_buffers`.
        self._buffers: dict[str, NDArray] = {}

    def register_buffer(self, name: str, array: NDArray) -> None:
        """Registers a non-trainable array that moves with to_cpu/to_gpu."""
        self._buffers[name] = array
        super().__setattr__(name, array)

    @override
    def __setattr__(self, name: str, value: Any, /) -> None:
        """Sets an attribute and registers it if it is a Parameter or Module.

        Args:
            name: Name of the attribute.
            value: Value to assign. If it is a ``Parameter`` or a ``Module``,
                its name is recorded so that ``params`` can find it later.
        """
        if isinstance(value, Parameter):
            self._params[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        super().__setattr__(name, value)

    def __call__(self, *inputs: VariableLike):
        """Applies the layer to the given inputs.

        Inputs are converted to ``Variable`` objects, passed to ``forward``.
        Inputs to and Outputs from ``forward`` are stored as weak references.

        Args:
            *inputs: Input variables or arrays.

        Returns:
            A single ``Variable`` if ``forward`` produced one output,
            otherwise a tuple of ``Variable`` objects.

        Raises:
            AssertionError: If ``forward`` returned no outputs.
        """
        inputs = [as_variable(input) for input in inputs]
        ys = self.forward(*inputs)
        if not isinstance(ys, Sequence):
            ys = (ys,)
        outputs: list[Variable] = [as_variable(y) for y in ys]
        self.inputs = [weakref.ref(input) for input in inputs]
        self.outputs = [weakref.ref(output) for output in outputs]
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

    def _iter_modules(self) -> Generator["Module"]:
        yield self
        for m in self._modules.values():
            yield from m._iter_modules()

    def params(self) -> Generator[Parameter]:
        """Yields all parameters of this layer, including those of sub-layers.

        Yields:
            Each ``Parameter`` owned by this layer or, recursively, by any
            child ``Module``.
        """

        # Own parameters first, then those of child modules (registration order).
        yield from self._params.values()
        for module in self._modules.values():
            yield from module.params()

    def cleargrads(self):
        for param in self.params():
            param.cleargrad()

    def to_cpu(self):
        for param in self.params():
            param.to_cpu()

    def to_gpu(self):
        for param in self.params():
            param.to_gpu()
