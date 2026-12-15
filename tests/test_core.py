import pytest
import torch
from torch import nn

from lxt.explicit.core import Composite
from lxt.explicit.rules import IdentityRule, StopRelevanceRule


@pytest.mark.parametrize("rule", [IdentityRule, StopRelevanceRule])
def test_tracing_preserves_wrapped_module_relevance(rule):
    model = nn.Sequential(nn.GELU())
    x = torch.tensor([[0., 1.]], requires_grad=True)
    traced = Composite({nn.GELU: rule}).register(model, dummy_inputs={"input": x})

    expected = model(x)
    actual = traced(x)
    torch.testing.assert_close(actual, expected)
    expected_relevance, = torch.autograd.grad(expected, x, torch.ones_like(expected), allow_unused=True)
    actual_relevance, = torch.autograd.grad(actual, x, torch.ones_like(actual), allow_unused=True)
    if expected_relevance is None:
        assert actual_relevance is None
    else:
        torch.testing.assert_close(actual_relevance, expected_relevance)
