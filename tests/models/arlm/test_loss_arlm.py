"""Unit tests for the ARLM loss function."""

import pytest
import torch

from arlm.loss_arlm import ARLMLoss
from arlm.types_arlm import ARLMBatch
from tests.models._base import BaseLossTests
from xlm.utils.nn import masked_mean


class TestARLMLoss(BaseLossTests):
    """Tests for :class:`ARLMLoss`."""

    @pytest.fixture()
    def loss_fn(self, tiny_arlm_model, simple_tokenizer):
        return ARLMLoss(
            model=tiny_arlm_model,
            tokenizer=simple_tokenizer,
        )

    @pytest.fixture()
    def batch(self, arlm_batch):
        return arlm_batch

    # -- ARLM-specific tests beyond the base mixin --

    def test_loss_is_zero_when_all_targets_ignored(
        self, loss_fn, arlm_batch
    ):
        """When every target position is ``-100``, ``masked_mean`` divides a
        zero sum by ``1e-9`` and the batch loss is 0.
        """
        all_ignore_batch = ARLMBatch(
            input_ids=arlm_batch["input_ids"],
            attention_mask=arlm_batch["attention_mask"],
            target_ids=torch.full_like(arlm_batch["target_ids"], -100),
        )
        result = loss_fn(all_ignore_batch)
        assert "loss" in result
        assert torch.equal(result["loss"], torch.tensor(0.0))

    def test_loss_is_masked_mean_and_nlls_are_flat(
        self, loss_fn, arlm_batch
    ):
        """``loss`` is the active-token mean. ``nlls`` is flat and detached."""
        result = loss_fn(arlm_batch)
        nlls = result["nlls"]
        token_mask = result["token_mask"]
        assert nlls.ndim == 1
        assert nlls.shape == token_mask.shape
        assert nlls.shape[0] == arlm_batch["target_ids"].numel()
        assert not nlls.requires_grad
        assert torch.equal(
            token_mask, arlm_batch["target_ids"].reshape(-1).ne(-100)
        )
        assert torch.allclose(result["loss"], masked_mean(nlls, token_mask, dim=0))
        assert result["loss"].requires_grad
        result["loss"].backward()

    def test_loss_changes_when_targets_change(
        self, loss_fn, arlm_batch, simple_tokenizer
    ):
        """Sanity check that the loss actually depends on ``target_ids``
        (and not, e.g., always zero because of an over-eager ignore mask).
        """
        result_a = loss_fn(arlm_batch)
        # Shift all non-ignored targets by 1 in vocab space.
        new_targets = arlm_batch["target_ids"].clone()
        non_ignore = new_targets != -100
        new_targets[non_ignore] = (
            new_targets[non_ignore] + 1
        ) % simple_tokenizer.vocab_size
        result_b = loss_fn(
            ARLMBatch(
                input_ids=arlm_batch["input_ids"],
                attention_mask=arlm_batch["attention_mask"],
                target_ids=new_targets,
            )
        )
        assert not torch.equal(result_a["loss"], result_b["loss"])
