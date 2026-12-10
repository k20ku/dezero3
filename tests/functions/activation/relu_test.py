import numpy as np

import dezero.functions as F
from dezero.testing import gradient_check


def test_relu():
    rtol = 1e-4
    data = np.array([-5.0, -2.0, 2 * rtol, 1.0, 3.0])
    gradient_check(F.relu, data, rtol=rtol)
