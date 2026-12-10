import numpy as np
import pytest

from dezero.testing import CallableV, gradient_check


@pytest.mark.parametrize(
    argnames=("data", "f"),
    argvalues=[
        (np.random.randn(2, 2), lambda x: x.transpose()),
        (np.random.randn(4), lambda x: x.transpose(0)),
        (np.random.randn(3, 4, 5), lambda x: x.transpose(2, 0, 1)),
    ],
)
def test_transpose(data, f: CallableV):
    gradient_check(f, data)
