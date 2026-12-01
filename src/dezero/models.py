import os
import pathlib
from collections.abc import Callable
from typing import Unpack

import dezero.functions as F
import dezero.layers as L
from dezero import views
from dezero.core import Variable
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
        """
        Example:
            >>> import numpy as np
            >>> import dezero
            >>> x = dezero.Variable(np.random.randn(2,3), dtype=np.float32, name='x')
            >>> model = TwoLayerNet(4, 3)
            >>> from pathlib import Path
            >>> model.render(x, "~/quad.svg", save_dot=True)
            PosixPath('home/[user]/quad.svg')
            or
            WindowsPath('C:/Users/[user]/quad.svg')
            >>> model.render(x, Path.home()/"Downloads"/"quad.svg")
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
    """
    Multi-Layer Perceptron
    """

    def __init__(
        self, fc_output_sizes: Sizes, activation: Callable[..., Variable] = F.sigmoid
    ):
        super().__init__()
        self.activation = activation
        self.layers = list[L.Layer]()

        for i, out_size in enumerate(fc_output_sizes):
            layer = L.Linear(out_size=out_size)
            setattr(self, f"l{i}", layer)
            self.layers.append(layer)

    def forward(self, x):
        for l in self.layers[:-1]:
            x = self.activation(l(x))
        return self.layers[-1](x)
