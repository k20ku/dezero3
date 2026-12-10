from functools import partial

import numpy as np
import pytest

import dezero.functions as F
from dezero.core import Variable
from dezero.testing import cleargrads, gradient_check

SHAPES = [(1, 2, 3), (5, 2, 10), (30, 10, 3)]  # (N, in_size, out_size)
IDS = ["tiny", "spiral l0", "spiral l1"]


@pytest.mark.parametrize(
    "x, W, b",
    [
        (np.random.randn(1, 2), np.random.randn(2, 2), None),
        (np.random.randn(3, 2), np.random.randn(2, 2), np.random.randn(3, 2)),
        (np.random.randn(3, 2), np.random.randn(2, 2), np.random.randn(2)),
    ],
    ids=["b is None", "b is not broadcasted", "b is broadcasted"],
)
def test_linear(x, W, b):
    x = Variable(x)
    W = Variable(W)
    b = None if b is None else Variable(b)
    gradient_check(partial(F.linear, W=W, b=b), x)
    cleargrads(x, W, b)
    gradient_check(partial(F.linear, x, b=b), W)
    cleargrads(x, W, b)
    if b:
        gradient_check(partial(F.linear, x, W), b)
        cleargrads(x, W, b)


def _make(n, i, o, seed=0):
    # Seeded so that failures are reproducible
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((n, i)),
        rng.standard_normal((i, o)),
        rng.standard_normal(o),
    )


@pytest.mark.parametrize("shape", SHAPES, ids=IDS)
def test_linear_forward(shape):
    x, W, b = _make(*shape)
    y = F.linear(Variable(x), Variable(W), Variable(b))
    np.testing.assert_allclose(y.data, x @ W + b, rtol=1e-10)


@pytest.mark.parametrize("shape", SHAPES, ids=IDS)
def test_linear_forward_no_bias(shape):
    x, W, _ = _make(*shape)
    y = F.linear(Variable(x), Variable(W))
    np.testing.assert_allclose(y.data, x @ W, rtol=1e-10)


@pytest.mark.parametrize("wrt", ["x", "W", "b"])
@pytest.mark.parametrize("shape", SHAPES, ids=IDS)
def test_linear_backward(shape, wrt):
    # create_graph=False path (raw ndarray math).
    # gradient_check differentiates only w.r.t. its `x` argument,
    # so wrap the other inputs in a lambda.
    x, W, b = _make(*shape)
    if wrt == "x":
        gradient_check(lambda v: F.linear(v, Variable(W), Variable(b)), x)
    elif wrt == "W":
        gradient_check(lambda v: F.linear(Variable(x), v, Variable(b)), W)
    else:
        gradient_check(lambda v: F.linear(Variable(x), Variable(W), v), b)


@pytest.mark.parametrize("wrt", ["x", "W"])
def test_linear_backward_no_bias(wrt):
    x, W, _ = _make(5, 2, 10)
    if wrt == "x":
        gradient_check(lambda v: F.linear(v, Variable(W)), x)
    else:
        gradient_check(lambda v: F.linear(Variable(x), v), W)


def test_linear_double_backward():
    # create_graph=True path (Variable ops keep the graph).
    # L = sum(y * y), y = xW + b
    # gW = dL/dW = x^T (2y), and with s = sum(gW):
    #   ds/db[j]   = 2 * sum_n r[n]          (r[n] = sum_k x[n, k])
    #   ds/dW[k,j] = 2 * sum_n r[n] * x[n,k]
    x_data, W_data, b_data = _make(5, 2, 3)
    x, W, b = Variable(x_data), Variable(W_data), Variable(b_data)

    loss = F.sum(F.linear(x, W, b) ** 2)
    loss.backward(create_graph=True)
    gW = W.grad
    assert gW is not None
    for v in (x, W, b):
        v.cleargrad()

    gW.sum().backward()

    r = x_data.sum(axis=1)
    expected_b = np.full(3, 2 * r.sum())
    expected_W = np.tile((2 * x_data.T @ r)[:, None], (1, 3))
    assert b.grad is not None and W.grad is not None
    np.testing.assert_allclose(b.grad.data, expected_b, rtol=1e-8)
    np.testing.assert_allclose(W.grad.data, expected_W, rtol=1e-8)


@pytest.mark.parametrize("shape", SHAPES, ids=IDS)
def test_linear_grad_paths_consistent(shape):
    # Both branches (enable_backprop False/True) must give the same gradients.
    x_data, W_data, b_data = _make(*shape)

    def run(create_graph):
        x, W, b = Variable(x_data), Variable(W_data), Variable(b_data)
        F.sum(F.linear(x, W, b) ** 2).backward(create_graph=create_graph)
        return x, W, b

    fast, slow = run(False), run(True)
    for a, c in zip(fast, slow):
        np.testing.assert_allclose(a.grad.data, c.grad.data, rtol=1e-8)
        # The fast path must not leave a graph behind
        assert a.grad.creator is None
