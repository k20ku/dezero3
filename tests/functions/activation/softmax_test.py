import numpy as np
import pytest

import dezero.functions as F
from dezero.testing import gradient_check


@pytest.mark.parametrize(
    argnames=("x", "axis"),
    argvalues=[
        (np.ones(4), 0),
        (np.ones((2, 1)), 1),
        (np.ones((2, 2)), 1),
        (np.random.randn(5), 0),
        (np.random.randn(2, 1), 1),
        (np.random.randn(2, 2), 1),
    ],
    ids=["ones-ndim=0", "ones-ndim=1", "ones-ndim=2", "ndim=0", "ndim=1", "ndim=2"],
)
def test_softmax(x, axis):
    gradient_check(F.softmax, x, axis)
