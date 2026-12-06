import numpy as np
import pytest

import dezero.functions as F
from dezero.core import Variable
from dezero.testing import gradient_check

seed = 1945
rng = np.random.default_rng(seed)


def _silu_simple(x: np.ndarray) -> np.ndarray:
    # Reference implementation: x * sigmoid(x)
    return x * F.sigmoid_array(x)


@pytest.mark.parametrize(
    argnames="x",
    argvalues=[
        np.array([-2.0, -0.5, 0.0, 0.5, 2.0]),
        rng.standard_normal((3, 4)),
        rng.standard_normal((2, 3, 4)),
    ],
    ids=["1d fixed", "2d random", "3d random"],
)
def test_silu_forward(x):
    y = F.silu(Variable(x))
    np.testing.assert_allclose(y.data, _silu_simple(x), rtol=1e-6, atol=1e-8)


def test_silu_forward_zero():
    # silu(0) == 0
    y = F.silu(Variable(np.array([0.0])))
    assert isinstance(y, Variable)
    np.testing.assert_allclose(y.data, np.array([0.0]), atol=1e-12)


@pytest.mark.parametrize(
    argnames="x",
    argvalues=[
        rng.standard_normal(3),
        rng.standard_normal((3, 4)),
        rng.standard_normal((2, 3, 4)),
        # Large magnitudes check numerical stability of the sigmoid
        np.array([-10.0, -5.0, 5.0, 10.0]),
    ],
    ids=["1d", "2d", "3d", "large magnitude"],
)
def test_silu_backward(x):
    # create_graph=False path (raw ndarray math)
    gradient_check(F.silu, x)


@pytest.mark.parametrize(
    argnames="x",
    argvalues=[
        rng.standard_normal(3),
        rng.standard_normal((3, 4)),
    ],
    ids=["1d", "2d"],
)
def test_silu_double_backward(x):
    # create_graph=True path (Variable ops keep the graph for double backprop)
    x = Variable(x)
    y = F.silu(x)
    assert isinstance(y, Variable)
    y.backward(create_graph=True)
    gx = x.grad
    x.cleargrad()
    assert gx is not None
    gx.backward()

    # Analytical second derivative:
    #   s   = sigmoid(x)
    #   f'  = s * (1 + x * (1 - s))
    #   f'' = s * (1 - s) * (2 + x * (1 - 2 * s))
    xd = x.data
    s = F.sigmoid_array(xd)
    expected = s * (1 - s) * (2 + xd * (1 - 2 * s))
    np.testing.assert_allclose(x.grad.data, expected, rtol=1e-4, atol=1e-6)


def test_silu_grad_paths_consistent():
    # Both branches (enable_backprop True/False) must give the same gradient.
    x_data = rng.standard_normal((3, 4))

    x1 = Variable(x_data)
    F.silu(x1).backward(create_graph=False)

    x2 = Variable(x_data)
    F.silu(x2).backward(create_graph=True)

    np.testing.assert_allclose(x1.grad.data, x2.grad.data, rtol=1e-6, atol=1e-8)
