import numpy as np
import pytest

from dezero.testing import CallableV, gradient_check
from dezero.typing import NDArray


@pytest.mark.parametrize(
    argnames=("data", "f"),
    argvalues=[
        (np.random.randn(5), lambda x: x.sum()),
        (np.random.randn(4, 1, 6, 7), lambda x: x.sum(axis=(-1, -2))),
        (np.random.randn(5, 3), lambda x: x.sum(axis=1)),
        (np.random.randn(5, 3), lambda x: x.sum(axis=-1)),
        (np.random.randn(3, 3, 3, 3), lambda x: x.sum(axis=(2, 1))),
    ],
)
def test_sum(data: NDArray, f: CallableV):
    gradient_check(f, data)
