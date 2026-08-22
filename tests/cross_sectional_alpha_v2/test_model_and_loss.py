import numpy as np
import torch

from qlib.contrib.model.cross_sectional_alpha_v2 import (
    deterministic_full_signal_pairwise_logistic_loss,
    within_signal_pairwise_logistic_loss,
)


def test_pairwise_loss_prefers_correct_order():
    target = torch.tensor([-2.0, -1.0, 1.0, 2.0])
    cells = torch.zeros(4, dtype=torch.int64)
    correct = within_signal_pairwise_logistic_loss(target, target, cells)
    reversed_score = within_signal_pairwise_logistic_loss(-target, target, cells)
    assert correct < reversed_score


def test_pairwise_never_crosses_time_cells():
    target = torch.tensor([-2.0, 2.0, 2.0, -2.0])
    score = torch.tensor([-2.0, 2.0, -2.0, 2.0])
    cells = torch.tensor([1, 1, 2, 2])
    assert within_signal_pairwise_logistic_loss(score, target, cells) < 0.2


def test_fixed_full_signal_pairwise_is_deterministic_and_prefers_correct_order():
    target = np.r_[np.linspace(-2, 2, 20), np.linspace(-1, 1, 20)]
    cells = np.repeat([101, 102], 20)
    correct = deterministic_full_signal_pairwise_logistic_loss(
        target, target, cells, pairs_per_signal=128, seed=7
    )
    repeated = deterministic_full_signal_pairwise_logistic_loss(
        target, target, cells, pairs_per_signal=128, seed=7
    )
    reversed_score = deterministic_full_signal_pairwise_logistic_loss(
        -target, target, cells, pairs_per_signal=128, seed=7
    )
    assert correct == repeated
    assert correct < reversed_score


def test_fixed_full_signal_pairwise_ignores_input_row_order():
    target = np.linspace(-2, 2, 30)
    score = target + np.sin(np.arange(30)) * 0.01
    cells = np.repeat(301, 30)
    order = np.arange(29, -1, -1)
    first = deterministic_full_signal_pairwise_logistic_loss(
        score, target, cells, pairs_per_signal=256, seed=11
    )
    second = deterministic_full_signal_pairwise_logistic_loss(
        score[order], target[order], cells[order], pairs_per_signal=256, seed=11
    )
    assert first == second
