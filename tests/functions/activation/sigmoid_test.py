import numpy as np

import dezero.functions as F
from dezero.core import Variable
from dezero.testing import gradient_check


def sigmoid_simple(x):
    return 1 / (1 + F.exp(-x))


def test_sigmoid():
    xdata = np.random.randn(2, 3)
    x = Variable(xdata)
    gradient_check(F.sigmoid, x)
    x.cleargrad()

    y = F.sigmoid(x)
    y.backward()
    gx = x.grad
    assert gx is not None
    gx_data = gx.data
    x.cleargrad()

    y_s = sigmoid_simple(x)
    y_s.backward()
    gx_s = x.grad
    assert gx_s is not None
    gx_s_data = gx_s.data
    np.testing.assert_allclose(gx_data, gx_s_data)
