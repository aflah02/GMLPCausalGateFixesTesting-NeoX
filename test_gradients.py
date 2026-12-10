"""Compare the sequence projection and its backward pass to a per-token sum."""

from types import SimpleNamespace

import pytest
import torch

from megatron.model.gmlp import SpatialGatingUnit


@pytest.mark.parametrize("length,batch", [(1, 4), (7, 2), (4, 9), (12, 1), (12, 15)])
def test_gate_gradients(length, batch):
    torch.manual_seed(17)
    args = SimpleNamespace(seq_length=12, norm="layernorm", layernorm_epsilon=1e-5,
                           layernorm_fusion=False, use_bias_in_norms=True)
    unit = SpatialGatingUnit(args, d_ff=5).double()
    with torch.no_grad():
        unit.proj.weight.normal_()
        unit.proj.bias.normal_()
    x = torch.randn(length, batch, 10, dtype=torch.float64, requires_grad=True)
    actual = unit(x, None)
    residual, gate = x.chunk(2, dim=-1)
    gate = unit.norm(gate)
    weight, bias = unit.proj.weight, unit.proj.bias
    expected = torch.stack([
        residual[t] * (bias[t] + sum(weight[t, j] * gate[j] for j in range(t + 1)))
        for t in range(length)
    ])
    torch.testing.assert_close(actual, expected)

    upstream = torch.randn_like(actual)
    inputs = (x, weight, bias, unit.norm.weight, unit.norm.bias)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    for observed, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(observed, reference)
    dw, db = actual_grads[1:3]
    assert dw[:length, :length].tril().abs().sum() > 0
    assert dw.triu(1).count_nonzero() == dw[length:].count_nonzero() == 0
    assert db[length:].count_nonzero() == 0
