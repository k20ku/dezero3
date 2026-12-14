from collections.abc import Callable

import numpy

import dezero.functions as F
from dezero.core import Variable, VariableLike
from dezero.nn.linear import Linear
from dezero.nn.module import Module
from dezero.typing import Sizes


class MLP(Module):
    """Multi-Layer Perceptron.

    A stack of fully connected layers with an activation function applied
    between them. The activation is not applied after the last layer.

    Attributes:
        activation: Activation function applied after every layer except the
            last one.
        layers: The ``Linear`` layers in order. Each layer is also registered
            as an attribute named ``l0``, ``l1``, ... so that ``params`` can
            find it.
    """

    layers: list[Linear]

    def __init__(
        self,
        in_size: int,
        fc_output_sizes: Sizes,
        activation: Callable[..., Variable] = F.sigmoid,
        xp=numpy,
    ):
        """Initializes the MLP.

        Args:
            in_size: Input size of the first full-connected layer.
            fc_output_sizes: Output size of each full-connected layer, in
                order. The last value is the size of the model output.
            activation: Activation function applied between layers.
        """
        super().__init__()
        self.activation = activation
        self.layers: list[Linear] = []

        # Chain layers: each layer's input size is the previous layer's output size
        prev_size = in_size
        for i, out_size in enumerate(fc_output_sizes):
            layer = Linear(prev_size, out_size, name=f"layer{i}", xp=xp)
            setattr(self, f"layer{i}", layer)
            self.layers.append(layer)
            prev_size = out_size

    def forward(self, x: VariableLike):
        """Computes the forward pass of the MLP.

        Args:
            x: Input of shape ``(batch_size, in_size)``.

        Returns:
            The output of the last layer, of shape
            ``(batch_size, fc_output_sizes[-1])``.
        """
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)
