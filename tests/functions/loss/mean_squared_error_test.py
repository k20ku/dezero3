import numpy as np
import pytest

import dezero.functions as F
from dezero.core import Variable
from dezero.testing import gradient_check
from dezero.typing import NDArray


@pytest.mark.parametrize(
    argnames=("data0", "data1"),
    argvalues=[
        (np.random.randn(5), np.random.rand(5)),
        (np.random.randn(2, 2), np.random.rand(2)),
        (np.random.randn(), np.random.rand()),
    ],
    ids=["normal", "broadcast", "ndim=0"],
)
def test_mean_squared_error(data0: NDArray, data1: NDArray):
    x0 = Variable(data0)
    x1 = Variable(data1)
    f = F.mean_squared_error
    gradient_check(f, x1, x0)
    x0.cleargrad()
    x1.cleargrad()
    gradient_check(f, x0, x1)
