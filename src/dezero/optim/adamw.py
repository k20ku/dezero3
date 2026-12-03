from typing import cast

from dezero import Parameter
from dezero.optim.optimizer import Optimizer, ParamsT
from dezero.typing import xp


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
                # Lazy init: only params that actually receive gradients.
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = xp.zeros_like(param.data)  # m_t
                    state["exp_avg_sq"] = xp.zeros_like(param.data)  # v_t

                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]

                # Decoupled weight decay (the "W" in AdamW).
                param.data *= 1.0 - lr * wd

                # v_t depends on v_{t-1}, so update the stored buffer in place.
                m *= b1
                m += (1 - b1) * param.grad.data
                v *= b2
                v += (1 - b2) * param.grad * param.grad.data

                # Bias correction.
                m_hat = m / (1 - b1**t)
                v_hat = v / (1 - b2**t)
                param.data -= lr * m_hat / (xp.sqrt(v_hat) + eps)
