import weakref
from abc import ABC
from collections.abc import Generator, Sequence
from typing import Any, override

from dezero.core import Parameter, Variable, VariableLike, as_variables


class Module(ABC):
    """Base class for constructing module.

    A module wraps a computation (``forward``) and keeps track of the
    ``Parameter`` objects and child ``Module`` objects assigned as its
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
        """Sets an attribute and registers it if it is a Parameter or Module.

        Args:
            name: Name of the attribute.
            value: Value to assign. If it is a ``Parameter`` or a ``Module``,
                its name is recorded so that ``params`` can find it later.
        """
        if isinstance(value, (Parameter, Module)):
            self._params.add(name)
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

    def params(self) -> Generator[Parameter]:
        """Yields all parameters of this layer, including those of sub-layers.

        Yields:
            Each ``Parameter`` owned by this layer or, recursively, by any
            child ``Module``.
        """
        for name in self._params:
            obj = self.__dict__[name]

            if isinstance(obj, Module):
                yield from obj.params()
            else:
                yield obj

    def cleargrads(self):
        for param in self.params():
            param.cleargrad()

    def to_cpu(self):
        for param in self.params():
            param.to_cpu()

    def to_gpu(self):
        for param in self.params():
            param.to_gpu()
