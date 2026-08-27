from __future__ import annotations

import copy
import random

import numpy as np
import pytest
import torch

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.sampler import (
    FullSignalDistributedBatchSampler,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import (
    CrossSectionalV5InfrastructureError,
    capture_rng_state,
    make_exact_resume_checkpoint,
    restore_exact_resume_checkpoint,
    restore_rng_state,
)


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def _components():
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 5), torch.nn.Dropout(0.35), torch.nn.Linear(5, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 1.0 - 0.05 * step
    )
    signal_ids = np.repeat(np.asarray([11, 12, 13, 14, 15]), 4)
    sampler = FullSignalDistributedBatchSampler(
        signal_ids, world_size=1, rank=0, seed=700
    )
    return model, optimizer, scheduler, sampler, signal_ids


def _train_remaining(model, optimizer, scheduler, sampler, signal_ids):
    features = torch.arange(40, dtype=torch.float32).reshape(20, 2) / 20
    targets = torch.linspace(-0.5, 0.5, 20)
    losses = []
    for indices in sampler:
        signal = int(signal_ids[indices[0]])
        # Exercise all restored RNG streams, including model dropout.
        random_scale = 0.9 + 0.1 * random.random()
        numpy_shift = float(np.random.uniform(-0.01, 0.01))
        prediction = model(features[indices]).squeeze(1)
        loss = (
            (prediction * random_scale - targets[indices] - numpy_shift) ** 2
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        sampler.mark_consumed(signal)
        losses.append(float(loss.detach()))
    return losses


def _checkpoint_after_one_update():
    _seed(4321)
    model, optimizer, scheduler, sampler, signal_ids = _components()
    indices = next(iter(sampler))
    features = torch.arange(40, dtype=torch.float32).reshape(20, 2) / 20
    prediction = model(features[indices]).squeeze(1)
    optimizer.zero_grad(set_to_none=True)
    prediction.square().mean().backward()
    optimizer.step()
    scheduler.step()
    sampler.mark_consumed(int(signal_ids[indices[0]]))
    checkpoint = make_exact_resume_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        global_step=1,
        consumed_signal_count=1,
        config_sha256="frozen-config",
        implementation_code_identity_sha256="frozen-code",
        data_identity={"population": "same"},
        history=[],
        best_state={"step": -1},
    )
    return checkpoint


def _assert_nested_equal(left, right) -> None:
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_nested_equal(left_item, right_item)
    else:
        assert left == right


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA map_location probe")
def test_rng_restore_accepts_checkpoint_loaded_to_cuda(tmp_path) -> None:
    torch.cuda.set_device(0)
    state = capture_rng_state()
    path = tmp_path / "rng.pt"
    torch.save(state, path)
    expected = (
        random.random(),
        float(np.random.random()),
        torch.rand(4),
        torch.rand(4, device="cuda:0").cpu(),
    )
    mapped = torch.load(path, map_location=torch.device("cuda:0"), weights_only=False)
    assert mapped["torch_cpu"].is_cuda
    assert mapped["torch_cuda"].is_cuda
    restore_rng_state(mapped)
    actual = (
        random.random(),
        float(np.random.random()),
        torch.rand(4),
        torch.rand(4, device="cuda:0").cpu(),
    )
    assert expected[0] == actual[0]
    assert expected[1] == actual[1]
    assert torch.equal(expected[2], actual[2])
    assert torch.equal(expected[3], actual[3])


def test_rng_restore_rejects_non_byte_state() -> None:
    state = capture_rng_state()
    state["torch_cpu"] = torch.zeros(8, dtype=torch.float32)
    with pytest.raises(CrossSectionalV5InfrastructureError, match="CPU RNG tensor"):
        restore_rng_state(state)


def test_checkpoint_restores_exact_continuation() -> None:
    _seed(1234)
    model, optimizer, scheduler, sampler, signal_ids = _components()
    first_iterator = iter(sampler)
    for _ in range(2):
        indices = next(first_iterator)
        signal = int(signal_ids[indices[0]])
        random_scale = 0.9 + 0.1 * random.random()
        numpy_shift = float(np.random.uniform(-0.01, 0.01))
        features = torch.arange(40, dtype=torch.float32).reshape(20, 2) / 20
        targets = torch.linspace(-0.5, 0.5, 20)
        prediction = model(features[indices]).squeeze(1)
        loss = (
            (prediction * random_scale - targets[indices] - numpy_shift) ** 2
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        sampler.mark_consumed(signal)

    checkpoint = make_exact_resume_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        global_step=2,
        consumed_signal_count=2,
        config_sha256="frozen-config",
        implementation_code_identity_sha256="frozen-code",
        data_identity={"population": "same"},
        history=[{"global_step": 2, "loss": float(loss.detach())}],
        best_state={"step": 2, "metric": 0.1},
    )
    uninterrupted_losses = _train_remaining(
        model, optimizer, scheduler, sampler, signal_ids
    )
    uninterrupted_state = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }

    # Construction may consume RNG; restoration must reset it to the checkpoint.
    _seed(9876)
    resumed_model, resumed_optimizer, resumed_scheduler, resumed_sampler, _ = (
        _components()
    )
    progress = restore_exact_resume_checkpoint(
        checkpoint,
        model=resumed_model,
        optimizer=resumed_optimizer,
        scheduler=resumed_scheduler,
        sampler=resumed_sampler,
        expected_config_sha256="frozen-config",
        expected_implementation_code_identity_sha256="frozen-code",
        expected_data_identity={"population": "same"},
    )
    assert progress["global_step"] == 2
    assert progress["supervised_update_step"] == 2
    assert progress["consumed_signal_count"] == 2
    assert progress["history"] == checkpoint["history"]
    resumed_losses = _train_remaining(
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
        resumed_sampler,
        signal_ids,
    )
    assert resumed_losses == uninterrupted_losses
    for name, value in resumed_model.state_dict().items():
        assert torch.equal(value, uninterrupted_state[name])
    _assert_nested_equal(resumed_optimizer.state_dict(), optimizer.state_dict())
    assert resumed_scheduler.state_dict() == scheduler.state_dict()


def test_checkpoint_rejects_consumed_and_supervised_clock_drift() -> None:
    _seed(1234)
    model, optimizer, scheduler, sampler, signal_ids = _components()
    indices = next(iter(sampler))
    sampler.mark_consumed(int(signal_ids[indices[0]]))
    with pytest.raises(
        CrossSectionalV5InfrastructureError, match="consumed-signal clock"
    ):
        make_exact_resume_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            global_step=0,
            consumed_signal_count=0,
            config_sha256="frozen-config",
            implementation_code_identity_sha256="frozen-code",
            data_identity={"population": "same"},
            history=[],
            best_state={"step": -1},
        )


def test_checkpoint_restore_accepts_uninitialized_step_zero_state() -> None:
    _seed(111)
    model, optimizer, scheduler, sampler, _ = _components()
    checkpoint = make_exact_resume_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        global_step=0,
        consumed_signal_count=0,
        config_sha256="frozen-config",
        implementation_code_identity_sha256="frozen-code",
        data_identity={"population": "same"},
        history=[],
        best_state={"step": -1},
    )
    resumed_model, resumed_optimizer, resumed_scheduler, resumed_sampler, _ = (
        _components()
    )
    progress = restore_exact_resume_checkpoint(
        checkpoint,
        model=resumed_model,
        optimizer=resumed_optimizer,
        scheduler=resumed_scheduler,
        sampler=resumed_sampler,
        expected_config_sha256="frozen-config",
        expected_implementation_code_identity_sha256="frozen-code",
        expected_data_identity={"population": "same"},
    )
    assert progress["global_step"] == 0
    assert resumed_optimizer.state_dict()["state"] == {}
    assert resumed_scheduler.state_dict()["last_epoch"] == 0
    assert resumed_scheduler.state_dict()["_step_count"] == 1


def test_checkpoint_restore_rejects_scheduler_and_adamw_clock_drift() -> None:
    checkpoint = _checkpoint_after_one_update()

    changed = copy.deepcopy(checkpoint)
    changed["scheduler_state"]["last_epoch"] = 0
    with pytest.raises(
        CrossSectionalV5InfrastructureError, match="scheduler last_epoch drift"
    ):
        model, optimizer, scheduler, sampler, _ = _components()
        restore_exact_resume_checkpoint(
            changed,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            expected_config_sha256="frozen-config",
            expected_implementation_code_identity_sha256="frozen-code",
            expected_data_identity={"population": "same"},
        )

    changed = copy.deepcopy(checkpoint)
    changed["scheduler_state"]["_step_count"] = 1
    with pytest.raises(
        CrossSectionalV5InfrastructureError, match="scheduler _step_count drift"
    ):
        model, optimizer, scheduler, sampler, _ = _components()
        restore_exact_resume_checkpoint(
            changed,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            expected_config_sha256="frozen-config",
            expected_implementation_code_identity_sha256="frozen-code",
            expected_data_identity={"population": "same"},
        )

    changed = copy.deepcopy(checkpoint)
    changed["scheduler_state"]["_last_lr"][0] *= 2
    with pytest.raises(
        CrossSectionalV5InfrastructureError,
        match="scheduler/optimizer learning-rate drift",
    ):
        model, optimizer, scheduler, sampler, _ = _components()
        restore_exact_resume_checkpoint(
            changed,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            expected_config_sha256="frozen-config",
            expected_implementation_code_identity_sha256="frozen-code",
            expected_data_identity={"population": "same"},
        )

    changed = copy.deepcopy(checkpoint)
    first_state = next(iter(changed["optimizer_state"]["state"].values()))
    first_state["step"] = first_state["step"] + 1
    with pytest.raises(
        CrossSectionalV5InfrastructureError,
        match="AdamW updated-parameter step drift",
    ):
        model, optimizer, scheduler, sampler, _ = _components()
        restore_exact_resume_checkpoint(
            changed,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            expected_config_sha256="frozen-config",
            expected_implementation_code_identity_sha256="frozen-code",
            expected_data_identity={"population": "same"},
        )


def test_checkpoint_restore_rechecks_loaded_optimizer_scheduler_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _checkpoint_after_one_update()
    model, optimizer, scheduler, sampler, _ = _components()
    original_load_state_dict = optimizer.load_state_dict

    def load_then_corrupt(state):
        original_load_state_dict(state)
        optimizer.param_groups[0]["lr"] *= 2

    monkeypatch.setattr(optimizer, "load_state_dict", load_then_corrupt)
    with pytest.raises(
        CrossSectionalV5InfrastructureError,
        match="restored scheduler/optimizer learning-rate drift",
    ):
        restore_exact_resume_checkpoint(
            checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            expected_config_sha256="frozen-config",
            expected_implementation_code_identity_sha256="frozen-code",
            expected_data_identity={"population": "same"},
        )
