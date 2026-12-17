import os
import tempfile
import weakref
from abc import ABC
from collections.abc import Generator
from pathlib import Path
from typing import Any, override

import numpy as np

import dezero.cuda
from dezero.core import Parameter, Variable, VariableLike, as_variable


def _remove_from(name, *dicts_or_sets):
    for d in dicts_or_sets:
        if name in d:
            if isinstance(d, dict):
                del d[name]
            else:
                d.discard(name)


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
    _params: dict[str, Parameter | None]
    _modules: dict[str, "Module | None"]

    def __init__(self):
        """Initializes the registry of parameter and sub-layer names."""
        super().__setattr__("_params", dict[str, Parameter | None]())
        super().__setattr__("_modules", dict[str, Parameter | None]())

    @override
    def __setattr__(self, name: str, value: Any, /) -> None:
        """Sets an attribute and registers it if it is a Parameter or Module.

        Args:
            name: Name of the attribute.
            value: Value to assign. If it is a ``Parameter`` or a ``Module``,
                its name is recorded so that ``params`` can find it later.
        """
        _params = self.__dict__.get("_params")  # None if "_params" not exists
        if isinstance(value, Parameter):
            if _params is None:
                raise AttributeError(
                    "cannot assign parameters before Module.__init__ call"
                )
            _remove_from(name, self.__dict__, self._modules)
            self.register_parameter(name, value)
        elif _params is not None and name in _params:
            if value is not None:
                raise TypeError(
                    f"cannot assign '{type(value).__name__}' as parameter '{name}'."
                )
            self.register_parameter(name, value)
        else:
            _modules = self.__dict__.get("_modules")  # None if "_params" not exists
            if isinstance(value, Module):
                if _modules is None:
                    raise AttributeError(
                        "cannot assign modules before Module.__init__ call"
                    )
                _remove_from(name, self.__dict__, self._params)
                self.register_module(name, value)
            elif _params is not None and name in _params:
                if value is not None:
                    raise TypeError(
                        f"cannot assign '{type(value).__name__}' as module '{name}'."
                    )
                self.register_module(name, value)
            else:
                super().__setattr__(name, value)

    def __getattr__(self, name: str, /) -> Any:
        if "_params" in self.__dict__:
            _params = self.__dict__["_params"]
            if name in _params:
                return _params[name]
        if "_modules" in self.__dict__:
            _modules = self.__dict__["_modules"]
            if name in _modules:
                return _modules[name]
        raise AttributeError(f"'{type(self).__name__}' has no attribute name '{name}'.")

    def register_parameter(self, name: str, value: Parameter | None):
        if "_params" not in self.__dict__:
            raise AttributeError(
                "cannot assign parameter before Module.__init__() call"
            )
        elif hasattr(self, name) and name not in self._params:
            raise KeyError(f"attribute '{name}' already exists.")

        if value is None:
            self._params[name] = None
        else:
            self._params[name] = value

    def register_module(self, name: str, value: "Module | None"):
        if "_modules" not in self.__dict__:
            raise AttributeError("cannot assign modules before Module.__init__() call")
        elif hasattr(self, name) and name not in self._modules:
            raise KeyError(f"attribute '{name}' already exists.")

        if value is None:
            self._modules[name] = None
        else:
            self._modules[name] = value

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
        inputs: list[Variable] = [as_variable(input) for input in inputs]
        ys = self.forward(*inputs)
        if not isinstance(ys, tuple):
            ys = (ys,)
        outputs: list[Variable] = [as_variable(y) for y in ys]
        self.inputs = [weakref.ref(input) for input in inputs]
        self.outputs = [weakref.ref(output) for output in outputs]
        if len(outputs) == 0:
            raise AssertionError("Expected code to be unreachable")

        return tuple(outputs) if len(outputs) > 1 else outputs[0]

    def forward(self, *inputs: VariableLike) -> Any:
        """Defines the forward computation of the layer.

        Subclasses should override this method.

        Args:
            *inputs: Input variables or arrays.

        Returns:
            The output variable(s) of the layer.
        """

    def modules(self) -> Generator["Module"]:
        yield self
        for m in self._modules.values():
            if m is not None:
                yield from m.modules()

    def cleargrads(self):
        for param in self.params():
            param.cleargrad()

    def to_cpu(self):
        for param in self.params():
            param.to_cpu()

    def to_gpu(self):
        for param in self.params():
            param.to_gpu()

    def params(self) -> Generator[Parameter]:
        """Yields all parameters of this layer, including those of sub-layers.

        Yields:
            Each ``Parameter`` owned by this layer or, recursively, by any
            child ``Module``.
        """

        # Own parameters first, then those of child modules (registration order).
        for param in self._params.values():
            if param is not None:
                yield param
        for module in self._modules.values():
            if module is not None:
                yield from module.params()

    def named_params(self, prefix: str = "") -> Generator[tuple[str, Parameter]]:
        """Yields all parameters of this layer, including those of sub-layers with its name.

        The returned pairs are (hierarchical_name, parameter) s.

        Yields:
            Each ``Parameter`` owned by this layer or, recursively, by any
            child ``Module``.
        """

        # Own parameters first, then those of child modules (registration order).
        for name, param in self._params.items():
            if param is not None:
                yield (prefix + "/" + name if prefix else name), param
        for name, module in self._modules.items():
            if module is not None:
                yield from module.named_params(
                    prefix=prefix + "/" + name if prefix else name
                )

    def state_dict(self):
        return {k: p.data for k, p in self.named_params()}

    def load_state_dict(self, state_dict: dict[str, np.ndarray]):
        params = dict(self.named_params())

        # Check if there are missing keys both
        missing = params.keys() - set(state_dict.keys())
        unexpected = set(state_dict.keys()) - params.keys()
        if missing or unexpected:
            raise KeyError(
                f"missing keys: {sorted(missing)}, "
                + f"unexpected keys: {sorted(unexpected)}"
            )

        # Read each array once, check its shape, and keep it.
        loaded = {}
        mismatched = list[str]()
        for key, param in params.items():
            arr = state_dict[key]  # NpzFile reads from disk here, only once.
            if param.shape != arr.shape:
                mismatched.append(
                    f"{key}: model {param.data.shape} vs file {arr.shape}"
                )
            loaded[key] = arr
        if mismatched:
            raise ValueError("shape mismatch:\n  " + "\n  ".join(mismatched))

        # Assign params only after all check passed
        for key, param in params.items():
            param.data = loaded[key]

    def save_weights(self, path: os.PathLike | str):
        array_dict = {k: dezero.cuda.to_cpu(v) for k, v in self.state_dict().items()}
        path = Path(path).absolute()
        fd, tmp_path = tempfile.mkstemp(dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez_compressed(f, **array_dict)
                # Flash to disk before replacing the original file
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, str(path))
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def load_weights(self, path: os.PathLike | str):
        path = Path(path).absolute()
        with np.load(str(path)) as npz:
            self.load_state_dict(npz)
