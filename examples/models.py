from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

import dezero.functions as F
import dezero.layers as L
import dezero.views as vue
from dezero import Variable


class TwoLayerNet(L.Model):
    def __init__(self, hidden_size: int, out_size: int):
        super().__init__()
        self.l1 = L.Linear(hidden_size)
        self.l2 = L.Linear(out_size)

    def forward(self, x):
        y = F.sigmoid(self.l1(x))
        y = self.l2(y)
        return y


def generate_dataset():
    np.random.seed(0)
    x = np.random.randn(100, 1)
    y = np.sin(2 * np.pi * x) + np.random.rand(100, 1)
    return x, y

def get_lr(it: int, max_lr: float, warmup_iters: int, max_iters: int):
    # warmup: 0 -> max_lr
    if it < warmup_iters:
        return max_lr * (it / warmup_iters)
    # annealing: max_lr -> 0
    if it < max_iters:
        progress = (it - warmup_iters) / (max_iters - warmup_iters)
        return max_lr * (1.0 - progress)

    return 0.0

def train():
    """
    Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101.

    Algorithm 2 Adam with L2 regularization and Adam with decoupled weight decay (AdamW)
    """
    # setup hyper params
    α, β1, β2, ϵ = 0.001, 0.9, 0.999, 1e-8
    λ = 1e-3 # weight_decay
    max_lr = 6e-4
    warmup_iters = 100
    max_iters = 10000
    hidden_size = 10

    model = TwoLayerNet(hidden_size=hidden_size, out_size=1)
    x, y = generate_dataset()
    losses = []
    for i in tqdm(range(max_iters), "learning two layers..."):
        y_pred = model(x)
        loss = F.mean_squared_error(y, y_pred)
        model.cleargrads()
        loss.backward()

        for p in model.params():
            lr = get_lr(i, max_lr, warmup_iters, max_iters)
            p.data -=  lr * p.grad.data

        losses.append(float(loss.data.squeeze()))

    plt.plot(range(max_iters), losses)
    plt.xscale("log")
    path = Path.home()/"Downloads"/"loss.png"
    plt.savefig(path)
    print(path)

if __name__ == "__main__":
    train()
