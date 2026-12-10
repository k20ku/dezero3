import numpy as np

import dezero.functions as F
from dezero.core import Variable
from dezero.testing import gradient_check


def test_tanh_numgrad():
    data = np.linspace(-1, 1, 100)

    gradient_check(F.tanh, data)


def rawtanh(x: Variable) -> Variable:
    return (F.exp(x) - F.exp(-x)) / (F.exp(x) + F.exp(-x))


def test_tanh():
    data = np.linspace(-10, 10, 1000)
    x = Variable(data)
    y = F.tanh(x)
    wanty = rawtanh(x)

    np.testing.assert_allclose(y.data, wanty.data)

    y.backward()
    assert x.grad is not None
    gxd = x.grad.data

    x.cleargrad()

    wanty.backward(create_graph=True)
    assert x.grad is not None
    gwantxd = x.grad.data

    np.testing.assert_allclose(gxd, gwantxd)

    np.testing.assert_allclose(gxd, 1 - np.tanh(data) ** 2)
