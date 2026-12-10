import numpy as np
import pytest

import dezero.functions as F
from dezero.core import Variable
from dezero.testing import gradient_check


@pytest.mark.parametrize(
    argnames=("data", "slices"),
    argvalues=[
        (np.random.randn(2, 3), 1),
        (np.random.randn(2, 2), np.array([0, 0, 1])),
        (np.random.randn(3, 3, 3), slice(2)),
        (np.random.randn(3, 5, 3), (1, slice(None), slice(None, 2))),
    ],
    ids=["[1]", "[[0], [0], [1]]", "[:2]", "[1, :, :2]"],
)
def test_get_item(data, slices):
    x = Variable(data)
    gradient_check(F.get_item, x, slices)


def get_item_grad(gy, slices, in_shape) -> Variable:
    import dezero.functions.array

    return dezero.functions.array.GetItemGrad(slices, in_shape)(gy)


@pytest.mark.parametrize(
    argnames=("gy", "slices", "in_shape"),
    argvalues=[
        (
            np.arange(2 * 2, dtype=np.float64).reshape(2, 2),
            (slice(1, 3), slice(None, 2)),
            (5, 2),
        ),
        (np.random.randn(2, 1), (1, slice(None), slice(1, 3, 2)), (3, 2, 4)),
    ],
    ids=["(5, 2)[1:3, 0:2] -> (2, 2)", "(3, 2, 4)[1, :, 1:3:2]"],
)
def test_get_item_grad(gy, slices, in_shape):
    gradient_check(get_item_grad, gy, slices, in_shape)
