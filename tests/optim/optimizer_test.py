"""Spec-level tests for the Optimizer base class.

Framework-dependent parts: the `Parameter` import and the one line in
`test_zero_grad` (DeZero: `a.grad = dezero.Variable(np.ones(1))`).
"""

import numpy as np
import pytest

from dezero.core import Parameter
from dezero.optim import ParamsT
from dezero.optim.optimizer import Optimizer


class Dummy(Optimizer):
    """Minimal concrete optimizer: counts steps per parameter in its state."""

    def __init__(self, params: ParamsT):
        super().__init__(params, dict(lr=0.1, weight_decay=0.0))

    def step(self) -> None:
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                state["count"] = state.get("count", 0) + 1


@pytest.fixture
def ab():
    return Parameter([1.0]), Parameter([2.0])


# ----------------------------------------------------------- construction
@pytest.mark.parametrize("wrap", [list, iter], ids=["list", "generator"])
def test_flat_iterable_becomes_one_group_with_defaults(ab, wrap):
    a, b = ab
    opt = Dummy(wrap([a, b]))
    assert len(opt.param_groups) == 1
    group = opt.param_groups[0]
    assert group["params"] == [a, b]
    assert (group["lr"], group["weight_decay"]) == (0.1, 0.0)


def test_group_values_override_defaults(ab):
    a, b = ab
    opt = Dummy([{"params": [a], "lr": 0.5}, {"params": [b]}])
    assert opt.param_groups[0]["lr"] == 0.5
    assert opt.param_groups[1]["lr"] == 0.1
    assert opt.param_groups[0]["weight_decay"] == 0.0  # missing keys filled


def test_named_params_keep_their_names_in_order(ab):
    a, b = ab
    opt = Dummy([("a", a), ("b", b)])
    group = opt.param_groups[0]
    assert group["params"] == [a, b]
    assert group["param_names"] == ["a", "b"]


def test_add_param_group_fills_defaults(ab):
    a, b = ab
    opt = Dummy([a])
    opt.add_param_group({"params": [b], "lr": 0.5})
    assert [group["params"] for group in opt.param_groups] == [[a], [b]]
    assert opt.param_groups[1]["lr"] == 0.5
    assert opt.param_groups[1]["weight_decay"] == 0.0


@pytest.mark.parametrize(
    "make_args, error",
    [
        (lambda a, b: [], ValueError),  # empty
        (lambda a, b: a, TypeError),  # bare Parameter
        (lambda a, b: [np.zeros(3)], TypeError),  # not a Parameter
        (lambda a, b: [a, a], ValueError),  # duplicate in a group
        (
            lambda a, b: [{"params": [a]}, {"params": [a, b]}],
            ValueError,
        ),  # in two groups
        (lambda a, b: [{"params": [("a", a), b]}], ValueError),  # named + unnamed
        (lambda a, b: [{"params": [("a", a)]}, {"params": [b]}], ValueError),
        (lambda a, b: [{"params": [a]}, {"params": [("b", b)]}], ValueError),
    ],
    ids=[
        "empty",
        "bare-param",
        "non-param",
        "dup-in-group",
        "dup-across-groups",
        "mixed-in-group",
        "named-then-unnamed",
        "unnamed-then-named",
    ],
)
def test_invalid_params_are_rejected(ab, make_args, error):
    with pytest.raises(error):
        Dummy(make_args(*ab))


# -------------------------------------------------------------- zero_grad
def test_zero_grad(ab):
    a, b = ab
    opt = Dummy([{"params": [a]}, {"params": [b]}])
    a.grad = np.ones(1)  # DeZero: dezero.Variable(np.ones(1))
    b.grad = np.ones(1)
    opt.cleargrads()
    assert a.grad is None and b.grad is None


# ------------------------------------------------------------- state_dict
def build():
    a, b = Parameter([1.0]), Parameter([2.0])
    return [a, b], Dummy([{"params": [a], "lr": 0.5}, {"params": [b]}])


def test_state_dict_round_trip_restores_state_and_hyperparameters():
    _, opt = build()
    opt.step()
    opt.step()
    opt.param_groups[0]["lr"] = 0.01  # e.g. changed by an LR scheduler
    sd = opt.state_dict()

    params2, opt2 = build()
    opt2.load_state_dict(sd)
    assert opt2.param_groups[0]["lr"] == 0.01
    assert [opt2.state[param]["count"] for param in params2] == [2, 2]


def test_load_state_dict_rejects_mismatched_structure():
    _, opt = build()
    sd = opt.state_dict()

    with pytest.raises(ValueError):  # different number of groups
        Dummy([Parameter([1.0])]).load_state_dict(sd)

    a, b, c = Parameter([1.0]), Parameter([2.0]), Parameter([3.0])
    with pytest.raises(ValueError):  # different group size
        Dummy([{"params": [a, c]}, {"params": [b]}]).load_state_dict(sd)
