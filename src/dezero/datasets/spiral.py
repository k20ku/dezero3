import numpy as np
from numpy.typing import NDArray

__all__ = ["get_spiral"]


def get_spiral(train=True, xp=np) -> tuple[NDArray, NDArray]:
    seed = 1984 if train else 2020
    xp.random.seed(seed=seed)

    num_data, num_class, input_dim = 100, 3, 2
    data_size = num_class * num_data
    x = xp.zeros((data_size, input_dim), dtype=np.float32)
    t = xp.zeros(data_size, dtype=int)

    for j in range(num_class):
        for i in range(num_data):
            rate = i / num_data
            radius = 1.0 * rate
            theta = j * 4.0 + 4.0 * rate + xp.random.randn(dtype=np.float32) * 0.2
            ix = num_data * j + i
            x[ix] = xp.array(
                [radius * xp.sin(theta), radius * xp.cos(theta)], dtype=np.float32
            ).flatten()
            t[ix] = j
    # Shuffle
    indices = xp.random.permutation(num_data * num_class)
    x = x[indices]
    t = t[indices]
    return x, t
