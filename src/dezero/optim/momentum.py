from typing import cast

import numpy as np

from dezero.core import Parameter

from .optimizer import Optimizer, ParamsT


class Momentum(Optimizer):
    def __init__(self, params: ParamsT, lr: float = 0.01, momentum: float = 0.9):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                p = cast(Parameter, p)
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["v"] = np.zeros_like(p.data)

                state["step"] += 1

                lr: float = group["lr"]
                m: float = group["momentum"]

                v: np.ndarray = state["v"]
                v = m * v - lr * grad.data
                state["v"] = v

                p.data = p.data + v
