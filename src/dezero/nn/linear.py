import math

import numpy as np

import dezero.functions as F
from dezero.core import Parameter, Variable
from dezero.typing import NDArray

from .module import Module


class Linear(Module):
    def __init__(
        self,
        in_size: int,
        out_size: int,
        nobias: bool = False,
        dtype=np.float32,
        name: str | None = None,
        xp=np,
    ):
        """Initializes the linear Module.

        Args:
            in_size: Number of input features.
            out_size: Number of output features.
            nobias: If ``True``, no bias parameter is created.
            dtype: Data type of the parameters.
        """
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size
        self.dtype = dtype
        self.name = name
        layer_name = "" if name is None else name
        self.w: Parameter = Parameter(
            data=self._init_weight(),
            name=f"W_{layer_name}",
        )
        self.xp = xp
        if not nobias:
            self.b: Parameter = Parameter(
                xp.zeros(out_size, dtype=dtype),
                name=f"b_{layer_name}",
            )
        else:
            self.register_parameter("b", None)

    def _init_weight(self):
        """Initializes the weight parameter with LeCun normal initialization.

        Weights are drawn from a normal distribution scaled by
        ``sqrt(1 / in_size)``.

        Reference:
            LeCun, Y., Bottou, L., Orr, G. B., & Müller, K. R. (2002). Efficient backprop. In Neural networks: Tricks of the trade (pp. 9-50). Berlin, Heidelberg: Springer Berlin Heidelberg.
        """
        xp = self.xp
        In, Out = self.in_size, self.out_size
        # https://cseweb.ucsd.edu/classes/wi08/cse253/Handouts/lecun-98b.pdf
        weight = math.sqrt(1 / In)
        # assign dtype=self.dtype since np.sqrt returns default np.float64
        W_data = weight * xp.random.randn(In, Out).astype(self.dtype)
        return W_data

    def forward(self, x: Variable | NDArray):
        """Computes the affine transformation of the input.

        If the weight has not been initialized yet, ``in_size`` is inferred
        from ``x.shape[1]`` and the weight is created.

        Args:
            x: Input of shape ``(batch_size, in_size)``.

        Returns:
            A ``Variable`` of shape ``(batch_size, out_size)``.

        Raises:
            ValueError: If ``x`` has fewer than 2 dimensions.
        """
        if x.ndim < 2:
            raise ValueError(f"x.ndim={x.ndim}, x must have at least 2 dimensions")

        y = F.linear(x, self.w, self.b)
        return y
