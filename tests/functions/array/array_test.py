import numpy as np

import dezero.functions as F
from dezero.core import Variable
from dezero.testing import gradient_check


def test_matmul():
    data_x = np.random.randn(3, 4)
    data_W = np.random.randn(4, 4)
    x = Variable(data_x)
    W = Variable(data_W)
    gradient_check(lambda _x: F.matmul(_x, W), x)
    x.cleargrad()
    W.cleargrad()
    gradient_check(lambda _W: F.matmul(x, _W), W)
