from typing import cast

import dezero.backend
from dezero import Parameter
from dezero.optim.optimizer import Optimizer, ParamsT


class AdamW(Optimizer):
    def __init__(
        self, params: ParamsT, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2
    ):
        super().__init__(
            params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        )

    def step(self) -> None:
        for group in self.param_groups:
            # Always read hyperparameters from the group, not from self.
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            b1, b2 = group["betas"]
            for param in group["params"]:
                param = cast(Parameter, param)
                if param.grad is None:
                    continue
                state = self.state[param]
                # Decide the backend from the parameter itself, not a global xp.
                xp = dezero.backend.get_array_module(param.data)
                # Lazy init: only params that actually receive gradients.
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = xp.zeros_like(param.data)  # m_t
                    state["exp_avg_sq"] = xp.zeros_like(param.data)  # v_t

                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]

                grad = param.grad.data
                param.data *= 1.0 - lr * wd

                m *= b1
                m += (1 - b1) * grad
                v *= b2
                v += (1 - b2) * grad**2

                # Fold bias corrections into scalars to avoid temporary arrays.
                # xp.sqrt(v_hat) = xp.sqrt(v / (1 - b2**t)) = xp.sqrt(v)/(1-b2**t)**0.5
                # v -> / -> xp.sqrt duplicates numpy operation
                step_size = lr / (1 - b1**t)
                denom = xp.sqrt(v)
                denom /= (1 - b2**t) ** 0.5
                denom += eps
                param.data -= step_size * m / denom
