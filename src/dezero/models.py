import os
import pathlib
from collections.abc import Callable
from typing import Unpack

import dezero.functions as F
import dezero.layers as L
from dezero.core import Variable, VariableLike
from dezero.typing import Sizes
from dezero.utils.graph import render
from dezero.views import GraphAttrs


class Model(L.Layer):
    def render(
        self,
        *inputs: Variable,
        to_file: os.PathLike | str = pathlib.Path.home() / "model.png",
        view=False,
        save_dot=False,
        verbose=True,
        **attrs: Unpack[GraphAttrs],
    ) -> pathlib.Path:
        """Renders the computational graph of the model as an image.

        Runs a forward pass with the given inputs and draws the graph that
        leads to the output, which is named ``"y"`` in the rendering.

        Args:
            *inputs: Input variables passed to ``forward``.
            to_file: Path of the output file. The extension determines the
                image format (e.g. ``.png``, ``.svg``).
            view: If ``True``, open the rendered file after creating it.
            save_dot: If ``True``, keep the intermediate DOT file instead of
                cleaning it up.
            verbose: If ``True``, show detailed information on the nodes.
            **attrs: Additional graph attributes (see ``GraphAttrs``).

        Returns:
            The path of the rendered file.

        Example:
            >>> import numpy as np
            >>> import dezero
            >>> x = dezero.Variable(np.random.randn(2,3), dtype=np.float32, name='x')
            >>> model = TwoLayerNet(4, 3)
            >>> from pathlib import Path
            >>> import dezero.views as V
            >>> model.render(x, to_file="~/quad.svg", save_dot=True)
            PosixPath('home/[user]/quad.svg')
            or
            WindowsPath('C:/Users/[user]/quad.svg')
            >>> model.render(x, Path.home()/"Downloads"/"quad.svg", V.DARKLR)
            PosixPath('home/[user]/Downloads/quad.svg')
            or
            WindowsPath('C:/Users/[user]/Downloads/quad.svg')
        """
        y = self.forward(*inputs)
        y.name = "y"
        return render(
            y, to_file, view=view, cleanup=not save_dot, verbose=verbose, **attrs
        )


class MLP(Model):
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

    def __init__(
        self, fc_output_sizes: Sizes, activation: Callable[..., Variable] = F.sigmoid
    ):
        """Initializes the MLP.

        Args:
            fc_output_sizes: Output size of each full-connected layer, in
                order. The last value is the size of the model output.
            activation: Activation function applied between layers.
        """
        super().__init__()
        self.activation = activation
        self.layers = list[L.Layer]()

        for i, out_size in enumerate(fc_output_sizes):
            layer = L.Linear(out_size=out_size)
            setattr(self, f"l{i}", layer)
            self.layers.append(layer)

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
