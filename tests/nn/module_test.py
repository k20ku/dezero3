import numpy

import dezero.nn as nn
from dezero import Parameter
from dezero.testing import assert_allclose


class DummyScale(nn.Module):
    def __init__(self, init_scale: numpy.ndarray):
        super().__init__()
        self.scale = Parameter(data=init_scale)

    def forward(self, x):
        return x * self.scale


def test_module_params():
    init_scale = numpy.array(2.0)
    s = DummyScale(init_scale)
    params = list(s.params())
    assert any(p is s.scale for p in params)
    # Check if there is no duplicates or unexpected extras.
    assert len(params) == 1
    assert s.scale.shape == init_scale.shape
    assert_allclose(s.scale, init_scale)
