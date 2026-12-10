import numpy as np

from dezero.testing import gradient_check


def test_reshape():
    data = np.random.randn(3 * 4)
    gradient_check(lambda x: x.reshape(3, 4), data)
