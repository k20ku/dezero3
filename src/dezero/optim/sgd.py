from typing import cast

import dezero
from dezero.optim.optimizer import Optimizer, ParamsT


class SGD(Optimizer):
    def __init__(self, params: ParamsT, lr: float = 1e-2):
        super().__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            for param in group["params"]:
                param = cast(dezero.Parameter, param)
                if param.grad is None:
                    continue
                grad = param.grad.data
                lr: float = group["lr"]
                param.data -= lr * grad
