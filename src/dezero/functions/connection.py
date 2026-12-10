from dezero.core import Config, Function, Variable
from dezero.typing import NDArray

from .array import matmul, sum_to, sum_to_array

__all__ = [
    "linear",
]


class Linear(Function):
    def forward(self, x: NDArray, W: NDArray, b=None):
        y = x.dot(W)
        if b is not None:
            y += b
        return y

    def backward(self, gy: Variable):
        x, W, b = (*self.inputs, None) if len(self.inputs) == 2 else self.inputs
        # NOTE: Relies on Variable.backward mapping `create_graph` to
        # `Config.enable_backprop` (same assumption as SiLU.backward).
        if not Config.enable_backprop:
            # create_graph=False: no graph is built, so compute on raw ndarrays
            gx = Variable(gy.data.dot(W.data.T))
            gW = Variable(x.data.T.dot(gy.data))
            if b is None:
                return gx, gW
            return gx, gW, Variable(sum_to_array(gy.data, b.shape))
        # create_graph=True: use Variable ops so double backprop keeps the graph
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        if b is None:
            return gx, gW
        gb = sum_to(gy, b.shape)
        return gx, gW, gb


def linear(x, W, b=None) -> Variable:
    return Linear()(x, W) if b is None else Linear()(x, W, b)
