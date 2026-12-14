from typing import cast

import dezero.backend
from dezero.core import Parameter
from dezero.typing import NDArray

from .optimizer import Optimizer, ParamsT


class Momentum(Optimizer):
    def __init__(self, params: ParamsT, lr: float = 0.01, momentum: float = 0.9):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    def step(self):
        for group in self.param_groups:
            for param in group["params"]:
                param = cast(Parameter, param)
                if param.grad is None:
                    continue

                grad = param.grad
                state = self.state[param]
                # Decide the backend from the parameter itself, not a global xp.
                xp = dezero.backend.get_array_module(param.data)
                if len(state) == 0:
                    state["step"] = 0
                    state["v"] = xp.zeros_like(param.data)

                state["step"] += 1

                lr: float = group["lr"]
                m: float = group["momentum"]

                v: NDArray = state["v"]
                v *= m
                v -= lr * grad.data
                state["v"] = v

                param.data += v
