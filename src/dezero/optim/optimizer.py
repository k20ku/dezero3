"""Base class for optimizers.

This module provides :class:`Optimizer`, which manages parameter groups,
per-parameter state, and (de)serialization of optimizer state. Concrete
optimizers should subclass it and implement :meth:`Optimizer.step`.
"""

from abc import ABC
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any, Self, cast

import dezero.typing

type Args = tuple[Any, ...]
type Kwargs = dict[str, Any]

type ParamsT = (
    Iterable[dezero.Parameter]
    | Iterable[dict[str, Any]]
    | Iterable[tuple[str, dezero.Parameter]]
)


class Optimizer(ABC):
    """Base class for all optimizers.

    Parameters are organized into param groups. Each group is a dict that holds
    a ``"params"`` list together with group-specific hyperparameters, which
    fall back to ``defaults`` when not specified.

    Attributes:
        defaults: Default hyperparameters applied to every param group.
        state: Per-parameter state (e.g. momentum buffers), keyed by
            parameter.
        param_groups: List of param group dicts. Each dict contains
            ``"params"`` (a list of :class:`dezero.Parameter`), optionally
            ``"param_names"``, and the hyperparameters of the group.
    """

    type OptimizerPreHook = Callable[
        [Self, Args, Kwargs],  # type: ignore[misc]
        tuple[Args, Kwargs] | None,
    ]
    type OptimizerPostHook = Callable[[Self, Args, Kwargs], None]  # type: ignore[misc]

    _pre_hooks: dict[int, OptimizerPreHook]

    def __init__(self, params: ParamsT, defaults: dict[str, Any]):
        """Initializes the optimizer.

        Args:
            params: Parameters to optimize. Can be an iterable of
                :class:`dezero.Parameter`, an iterable of
                ``(name, parameter)`` tuples, or an iterable of param group
                dicts.
            defaults: Default hyperparameters used for any option that a
                param group does not specify.

        Raises:
            ValueError: If ``params`` is empty.

        Examples:
            >>> w0, w1 = dezero.Parameter([1,2]), dezero.Parameter(3)
            >>> opt = SGD([w0, w1])
            >>> w2 = dezero.Parameter(np.random.randn(2,1))
            >>> opt.add_param_group({"params": [w2], "lr": 0.02})
        """
        self.defaults = defaults
        self.state: defaultdict[dezero.Parameter, dict[str, Any]] = defaultdict(dict)
        self.param_groups: list[dict[str, Any]] = []

        param_groups = list(params)
        if len(param_groups) == 0:
            raise ValueError("optimizer got an empty parameter list")

        if not isinstance(param_groups[0], dict):
            param_groups = [{"params": param_groups}]

        for param_group in param_groups:
            self.add_param_group(cast(dict[str, Any], param_group))

    def add_param_group(self, param_group: dict[str, Any]):
        """Adds a param group to ``param_groups``.

        This is useful, for example, when fine-tuning a pretrained network and
        newly unfrozen layers need to be added to the optimizer.

        Args:
            param_group: Dict with a ``"params"`` key holding the parameters
                to optimize (a single :class:`dezero.Parameter`, or an
                ordered collection of parameters or ``(name, parameter)``
                tuples). Any other keys are group-specific hyperparameters;
                missing ones are filled from ``defaults``. The given dict is
                not modified; a shallow copy is stored instead.

        Raises:
            TypeError: If ``param_group`` is not a dict, ``"params"`` is a
                set, or any element is not a :class:`dezero.Parameter`.
            ValueError: If only some parameters are named, if the group
                contains duplicate parameters, if some parameters already
                belong to another group, or if named and unnamed groups
                are mixed.
        """
        if not isinstance(param_group, dict):
            raise TypeError(f"param_group must be a dict, but got {type(param_group)}")

        # Shallow-copy so that the caller's dict is not mutated below.
        param_group = dict(param_group)

        # a bare Parameter is iterable-looking but wrong
        params = param_group["params"]
        if isinstance(params, dezero.Parameter):
            params = [params]
        elif isinstance(params, set):
            raise TypeError(
                "Optimizer parameters need to be organized in ordered collections, "
                + "but the ordering of parameters in sets will change between runs. "
                + "Please use a list instead."
            )
        else:
            params = list(params)

        # Split `(name, param)` tuples (e.g. {"x", Parameter(...)})
        param_parameters: list[dezero.Parameter] = []
        param_names: list[str] = []
        for item in params:
            if isinstance(item, tuple):
                param_name, param_parameter = item
                param_names.append(param_name)
                param_parameters.append(param_parameter)
            else:
                param_parameters.append(item)

        param_group["params"] = param_parameters

        if param_names:
            if len(param_names) != len(param_parameters):
                raise ValueError(
                    "all optimizer params should be with/without names. Some params missing"
                )
            param_group["param_names"] = param_names

        # Admit only Parameter object so that param's grad is used in `step`
        for param in param_group["params"]:
            if not isinstance(param, dezero.Parameter):
                raise TypeError(
                    "optimizer can only optimize Parameters, ",
                    f"but got {type(param).__name__}",
                )

        # fill missing hyperparameters with defaults.
        for name, default in self.defaults.items():
            param_group.setdefault(name, default)

        # reject duplicate params so as to avoid duplicate update calls in `step`
        params = param_group["params"]
        if len(params) != len(set(params)):
            raise ValueError(
                "optimizer contains a parameter group with duplicate parameters."
            )

        # reject params that already belongs to another group.
        param_set: set[dezero.Parameter] = set()
        for group in self.param_groups:
            param_set.update(set(group["params"]))
            # If param group with names, new group must has a name.
            if ("param_names" in param_group) != ("param_names" in group):
                raise ValueError(
                    "all optimizer param groups should be with/without names. cannot add param group to the optimizer"
                )

        if not param_set.isdisjoint(set(param_group["params"])):
            raise ValueError("some parameters appear in more than one parameter group")

        self.param_groups.append(param_group)

    def cleargrads(self):
        """Resets the gradients of all registered parameters to ``None``."""
        for group in self.param_groups:
            for param in group["params"]:
                assert isinstance(param, dezero.Parameter)
                param.grad = None

    def step(self):
        """Performs a single optimization step.

        Updates all parameters in ``param_groups`` using their gradients.
        Subclasses should override this method.
        """

    def state_dict(self):
        """Returns the optimizer state as a dict.

        Parameters are not serializable, so each one is replaced by its index
        in registration order across all param groups.

        Returns:
            A dict with two entries:

            * ``"state"``: Per-parameter state keyed by parameter index.
              Arrays are copied so later updates do not affect the snapshot.
            * ``"param_groups"``: The param groups, with ``"params"``
              replaced by lists of parameter indices.
        Examples:
            >>> sd = optimizer.state_dict()
            >>> sd
            {'state': {},
             'param_groups': [{'lr': 0.001, 'params': [0]}, {'lr': 0.01, 'params': [1]}]}
        """
        # Parameters are not serializable, so replace them with running indices.
        # Save order indices instead of Tensors
        param_mappings: dict[int, int] = {}
        start_index = 0

        def pack_group(group: dict[str, Any]) -> dict[str, Any]:
            nonlocal start_index
            packed = {k: v for k, v in group.items() if k != "params"}
            param_mappings.update(
                {
                    id(p): i
                    for i, p in enumerate(group["params"], start_index)
                    if id(p) not in param_mappings
                }
            )
            packed["params"] = [param_mappings[id(p)] for p in group["params"]]
            start_index += len(packed["params"])
            return packed

        param_groups = [pack_group(g) for g in self.param_groups]
        # Remap state to use order indices as keys
        packed_state = {
            param_mappings[id(k)]: {
                name: (v.copy() if isinstance(v, dezero.typing.ndarray) else v)
                for name, v in st.items()
            }
            for k, st in self.state.items()
        }

        state_dict = {
            "state": packed_state,
            "param_groups": param_groups,
        }

        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restores the optimizer state from a dict.

        Saved indices are mapped back to parameters by registration order, so
        the optimizer must be built with parameters in the same order as when
        the state was saved.

        Args:
            state_dict: Optimizer state, as returned by :meth:`state_dict`.

        Raises:
            ValueError: If the number of param groups, or the number of
                parameters in any group, differs from the current optimizer.
        """
        if len(state_dict["param_groups"]) != len(self.param_groups):
            raise ValueError("loaded state has a different number of groups")

        # Map indices back to params by registration order.
        # This is why the order of params must match when restoring.
        id_to_param: dict[int, dezero.Parameter] = {}
        new_groups = []
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            if len(group["params"]) != len(saved["params"]):
                raise ValueError("loaded group has a different size")
            for p, idx in zip(group["params"], saved["params"]):
                id_to_param[idx] = p
            new_group = {k: v for k, v in saved.items() if k != "params"}
            new_group["params"] = group["params"]
            # load_state_dict, when building new groups
            if "param_names" in group and "param_names" not in new_group:
                new_group["param_names"] = group["param_names"]
            new_groups.append(new_group)

        self.state = defaultdict(dict)
        for idx, st in state_dict["state"].items():
            p = id_to_param[idx]
            self.state[p] = {
                k: (v.copy() if isinstance(v, dezero.typing.ndarray) else v)
                for k, v in st.items()
            }
        self.param_groups = new_groups
