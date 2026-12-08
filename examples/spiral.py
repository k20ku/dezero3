import math

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

import dezero
import dezero.functions as F
import dezero.nn as nn
import dezero.optim
import dezero.datasets

# hyperparam
max_epoch = 600
batch_size = 30
hidden_size = 10
lr = 1e-2


def train():
    x, t = dezero.datasets.get_spiral(train=True)
    activation = F.silu
    np.random.seed(2014)
    model = nn.MLP(
        in_size=x.shape[1],
        fc_output_sizes=(hidden_size, hidden_size, 3),
        activation=activation,
    )
    opt = dezero.optim.AdamW(model.params(), lr=lr)

    data_size = len(x)
    max_iter = math.ceil(data_size / batch_size)

    avg_losses = []

    for epoch in tqdm(range(max_epoch), "iterating in epoch..."):
        # shuffle dataset index
        index = np.random.permutation(data_size)
        sum_loss = 0

        for i in range(max_iter):
            # minibatch
            batch_index = index[i * batch_size : (i + 1) * batch_size]
            batch_x = x[batch_index]
            batch_t = t[batch_index]

            y = model(batch_x)
            loss = F.softmax_cross_entropy(y, batch_t)
            opt.cleargrads()
            loss.backward()
            opt.step()

            sum_loss += float(loss.data) * len(batch_t)

        avg_loss = sum_loss / data_size
        avg_losses.append(avg_loss)

    return avg_losses


if __name__ == "__main__":
    avg_losses = train()
    plt.plot(range(max_epoch), avg_losses)
    plt.xlabel("epoch")
    plt.ylabel("average loss in epoch")
    plt.title(f"AdamW (lr={lr})")
    plt.show()
