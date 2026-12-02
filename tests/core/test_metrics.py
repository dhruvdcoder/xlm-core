"""Unit tests for metric wrappers in ``xlm.metrics``."""

import math

import pytest
import torch
from torchmetrics import MeanMetric

from xlm.metrics import (
    MetricWrapper,
    TokenWeightedNLL,
    TokenWeightedPerplexity,
)


def _identity_update_fn(batch, loss_dict, tokenizer, **kwargs):
    """A trivial update_fn that passes ``value`` straight through."""
    return {"value": loss_dict["loss"]}


class TestMetricWrapper:
    """Tests for :class:`MetricWrapper`."""

    @pytest.fixture()
    def wrapper(self):
        return MetricWrapper(
            name="test_loss",
            metric=MeanMetric(),
            update_fn=_identity_update_fn,
            prefix="train/",
        )

    def test_update_and_compute(self, wrapper):
        batch = {}
        loss_dict = {"loss": torch.tensor(1.5)}
        wrapper.update(batch, loss_dict)
        value = wrapper.metric.compute()
        assert value.item() == pytest.approx(1.5)


def test_token_weighted_nll_and_perplexity_pool_tokens():
    """Epoch NLL is the pooled token mean, and perplexity is exp of that mean."""
    nll_metric = TokenWeightedNLL()
    ppl_metric = TokenWeightedPerplexity()
    # Three positions, two active. A second batch has one active token.
    nlls_a = torch.tensor([1.0, 3.0, 99.0])
    mask_a = torch.tensor([True, True, False])
    nlls_b = torch.tensor([10.0])
    mask_b = torch.tensor([True])
    for metric in (nll_metric, ppl_metric):
        metric.update(nlls_a, mask_a)
        metric.update(nlls_b, mask_b)
    expected_nll = (1.0 + 3.0 + 10.0) / 3.0
    assert nll_metric.compute().item() == pytest.approx(expected_nll)
    assert ppl_metric.compute().item() == pytest.approx(math.exp(expected_nll))
