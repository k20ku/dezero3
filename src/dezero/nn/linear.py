import dezero.functions as F
from dezero.core import Parameter, Variable
from dezero.typing import NDArray, xp

from .module import Module


class Linear(Module):
    def __init__(
        self,
        out_size: int,
        in_size: int | None = None,
        nobias: bool = False,
        dtype=xp.float32,
    ):
        """Initializes the linear Module.

        Args:
            out_size: Number of output features.
            in_size: Number of input features. If ``None``, it is inferred
                from the first input passed to ``forward``.
            nobias: If ``True``, no bias parameter is created.
            dtype: Data type of the parameters.
        """
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size
        self.dtype = dtype
        self.w: Parameter | None = None
        self.b: Parameter | None = (
            None if nobias else Parameter(xp.zeros(out_size, dtype=dtype), name="b")
        )

    def _init_W(self):
        """Initializes the weight parameter with LeCun normal initialization.

        Weights are drawn from a normal distribution scaled by
        ``sqrt(1 / in_size)``.

        Reference:
            LeCun, Y., Bottou, L., Orr, G. B., & Müller, K. R. (2002). Efficient backprop. In Neural networks: Tricks of the trade (pp. 9-50). Berlin, Heidelberg: Springer Berlin Heidelberg.
        """
        In, Out = self.in_size, self.out_size
        assert In is not None and Out is not None
        # https://cseweb.ucsd.edu/classes/wi08/cse253/Handouts/lecun-98b.pdf
        weight = xp.sqrt(
            1 / In, dtype=self.dtype
        )  # assign dtype=self.dtype since np.sqrt returns default np.float64
        W_data = weight * xp.random.randn(In, Out).astype(self.dtype)
        self.w = Parameter(W_data, name="W")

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
        if self.w is None:
            in_size = x.shape[1]
            self.in_size = in_size
            self._init_W()

        y = F.linear(x, self.w, self.b)
        return y
