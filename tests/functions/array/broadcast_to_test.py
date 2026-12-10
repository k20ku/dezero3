import numpy as np
import pytest

import dezero.functions as F
from dezero import Shape
from dezero.testing import gradient_check
from dezero.typing import NDArray


@pytest.mark.parametrize(
    argnames=("data", "shape"),
    argvalues=[
        (np.random.randn(5), (2, 5)),
        (np.random.randn(4, 2, 5), (3, 4, 2, 5)),
        (np.random.randn(4), (4,)),
    ],
)
def test_broadcast_to(data: NDArray, shape: Shape):
    f = lambda x: F.broadcast_to(x, shape=shape)
    gradient_check(f, data)
