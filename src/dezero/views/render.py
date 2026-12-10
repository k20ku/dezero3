import os
import pathlib
from typing import Unpack

from dezero.core import Variable
from dezero.nn.module import Module

from .attrs import GraphAttrs
from .graphviz import render as render_graph

__all__ = ["render_module", "render_output"]

render_output = render_graph


def render_module(
    model: Module,
    *inputs: Variable,
    to_file: os.PathLike | str = pathlib.Path.home() / "model.png",
    view=False,
    save_dot=False,
    verbose=True,
    **attrs: Unpack[GraphAttrs],
) -> pathlib.Path:
    """Renders the computational graph of the module as an image.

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
        >>> import dezero.nn as nn
        >>> x = dezero.Variable(np.random.randn(2,3), dtype=np.float32, name='x')
        >>> layers = nn.MLP((4, 3))
        >>> from pathlib import Path
        >>> import dezero.views as V
        >>> render_module(layers, x, to_file="~/quad.svg", save_dot=True)
        PosixPath('home/[user]/quad.svg')
        or
        WindowsPath('C:/Users/[user]/quad.svg')
        >>> model.render(x, Path.home()/"Downloads"/"quad.svg", V.DARKLR)
        PosixPath('home/[user]/Downloads/quad.svg')
        or
        WindowsPath('C:/Users/[user]/Downloads/quad.svg')
    """
    y = model.forward(*inputs)
    y.name = "y"
    return render_graph(
        y, to_file, view=view, cleanup=not save_dot, verbose=verbose, **attrs
    )
