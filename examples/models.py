from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

import dezero.functions as F
from dezero import nn
from dezero.optim import AdamW
from dezero.optim.lr_scheduler import d2z_lr


class TwoLayerNet(nn.Module):
    def __init__(self, hidden_size: int, out_size: int):
        super().__init__()
        self.l1 = nn.Linear(hidden_size)
        self.l2 = nn.Linear(out_size)

    def forward(self, x):
        y = F.sigmoid(self.l1(x))
        y = self.l2(y)
        return y


def generate_dataset():
    np.random.seed(0)
    x = np.random.randn(100, 1)
    y = np.sin(2 * np.pi * x) + np.random.rand(100, 1)
    return x, y


def train():
    """
    Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101.

    Algorithm 2 Adam with L2 regularization and Adam with decoupled weight decay (AdamW)
    """
    max_lr = 6e-4
    warmup_iters = 100
    max_iters = 10000
    hidden_size = 10

    model = TwoLayerNet(hidden_size=hidden_size, out_size=1)
    x, y = generate_dataset()
    opt = AdamW(model.params())
    losses = []
    for i in tqdm(range(max_iters), "learning two layers..."):
        lr = d2z_lr(i, max_lr, warmup_iters, max_iters)
        for group in opt.param_groups:
            group["lr"] = lr

        y_pred = model(x)
        loss = F.mean_squared_error(y, y_pred)
        loss.backward()
        opt.step()
        opt.cleargrads()
        losses.append(float(loss.data.squeeze()))

    plt.plot(range(max_iters), losses)
    plt.xscale("log")
    path = Path.home() / "Downloads" / "loss.png"
    plt.savefig(path)
    print(path)
    plt.show()


if __name__ == "__main__":
    train()
