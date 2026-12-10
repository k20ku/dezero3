import numpy as np
import pytest

import dezero.functions as F
from dezero import NDArray
from dezero.testing import gradient_check
from dezero.typing import Shape


@pytest.mark.parametrize(
    argnames=(
        "x",
        "shape",
        "want",
    ),
    argvalues=[
        ([[1, 1, 1], [1, 1, 1]], (3,), [2, 2, 2]),
        ([[1, 2, 3], [4, 5, 6]], (1, 3), [[5, 7, 9]]),
        (
            [[5, -1, 6], [8, 98, -18]],
            (2, 1),
            [[10], [88]],
        ),
    ],
)
def test_sum_to_array(x, shape, want):
    x = np.array(x)
    want = np.array(want)
    y = F.sum_to_array(x, shape)
    np.testing.assert_array_equal(y, want)


@pytest.mark.parametrize(
    argnames=("data", "shape"),
    argvalues=[
        (np.random.randn(2, 3), (2, 1)),
        (np.random.randn(4, 2, 5), (5,)),
    ],
)
def test_sum_to(data: NDArray, shape: Shape):
    f = lambda x: F.sum_to(x, shape=shape)
    gradient_check(f, data)
