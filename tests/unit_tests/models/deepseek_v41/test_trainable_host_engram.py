"""Compare Host Engram row updates and distributed gradients with references."""

from datetime import timedelta
import sys
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from torchturbo.models.deepseek_v41.engram.optimizer import ActiveRowAdam, HostEngramAdamW, HostEngramOptimizer
from torchturbo.models.deepseek_v41.engram.host_embedding import TrainableHostEmbedding


def test_active_row_adam_matches_torch_sparse_adam():
    initial = torch.arange(30, dtype=torch.float32).reshape(10, 3).div(16)
    actual = initial.clone()
    reference = torch.nn.Parameter(initial.clone())
    state = ActiveRowAdam()
    kwargs = {"lr": 0.03, "betas": (0.85, 0.97), "eps": 1e-8}
    torch_optimizer = torch.optim.SparseAdam([reference], **kwargs)
    for indices in ([1, 6], [0, 4], [4, 6, 8]):
        rows = torch.tensor(indices)
        values = (rows[:, None] - torch.arange(3)).float()
        state.step(actual, rows, values, **kwargs)
        reference.grad = torch.sparse_coo_tensor(rows[None], values, initial.shape)
        torch_optimizer.step()
        torch_optimizer.zero_grad()
        torch.testing.assert_close(actual, reference)
    saved = state.state_dict(3)
    assert saved["step"] == 3 and saved["rows"].numel() == 5
    dense_state = torch_optimizer.state[reference]
    for key in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(saved[key], dense_state[key][saved["rows"]])
    restored = ActiveRowAdam.from_state_dict(saved, 10, 3)
    torch.testing.assert_close(restored.state_dict(3), saved, rtol=0, atol=0)


def _gradient_worker(rank, root):
    dist.init_process_group(
        "gloo", init_method=(root / "gradient-gloo").as_uri(), rank=rank, world_size=4,
        timeout=timedelta(seconds=40),
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("edp", "ep"))
        ep, edp = mesh["ep"].get_group(), mesh["edp"].get_group()
        owner = dist.get_rank(ep)
        logical = torch.arange(21, dtype=torch.bfloat16).reshape(7, 3)
        padded = torch.nn.functional.pad(logical, (0, 0, 0, 1))
        original = padded[owner * 4:(owner + 1) * 4].clone()
        table = TrainableHostEmbedding(original.clone(), 7, ep, "gradient-test", requires_grad=True)
        unused = TrainableHostEmbedding(original.clone(), 7, ep, "unused", requires_grad=True)
        controller = HostEngramOptimizer({"active": table, "unused": unused}, edp, torch.device("cpu"))
        batch_rows = [[0, 0, 5], [], [1, 5], [6]]
        batch_coefficients = [[1, 2, 3], [], [4, 5], [7]]

        for ga in (1, 2):
            rows = torch.tensor(batch_rows[rank], dtype=torch.long)
            coefficients = torch.tensor(batch_coefficients[rank], dtype=torch.float32)
            for _ in range(ga):
                output = table(rows)
                torch.testing.assert_close(output, logical[rows], rtol=0, atol=0)
                (output.float() * coefficients[:, None]).sum().div(ga).backward()
            assert table.weight.grad is None
            controller.synchronize()
            assert controller.active_tables == {"active"}
            expected_rows = torch.tensor([0, 1] if owner == 0 else [1, 2])
            expected = torch.tensor([3, 4] if owner == 0 else [8, 7]).float()[:, None].expand(-1, 3) / 4
            torch.testing.assert_close(controller.gradients["active"], (expected_rows, expected), rtol=0, atol=0)
            assert controller.gradients["unused"][0].numel() == 0
            expected_norm = torch.tensor(3 * (3**2 + 4**2 + 8**2 + 7**2)).sqrt() / 4
            torch.testing.assert_close(controller.grad_norm(), expected_norm)
            controller.zero_grad()

        rows = torch.tensor([0, 5], dtype=torch.long) if rank == 0 else torch.empty(0, dtype=torch.long)
        for exceptional in (float("nan"), float("inf"), 1e20):
            output = table(rows).float()
            (output.sum() * (exceptional if rank == 0 else 1.0)).backward()
            controller.synchronize()
            if exceptional == 1e20:
                expected = torch.tensor(1e20, dtype=torch.bfloat16).float() / 4 * 6 ** 0.5
                torch.testing.assert_close(controller.grad_norm(), expected)
            else:
                with pytest.raises(FloatingPointError, match="Non-finite"):
                    controller.step(lr=0.1, betas=(0.9, 0.99), eps=1e-8)
            controller.zero_grad()
        torch.testing.assert_close(table.weight, original, rtol=0, atol=0)
        assert controller.states["active"].step_count == 0

        table(rows).float().sum().backward()
        controller.synchronize()
        controller.scale_gradients(0.5)
        controller.step(lr=0.25, betas=(0.9, 0.99), eps=1e-8)
        assert controller.states["active"].step_count == 1
        assert controller.states["unused"].step_count == 0
        assert not table.pending_gradients and controller.gradients is None
        changed = torch.nonzero((original != table.weight).any(dim=1), as_tuple=True)[0]
        torch.testing.assert_close(changed, torch.tensor([0 if owner == 0 else 1]))
        controller.save(root / "optimizer")
        saved = controller.states["active"].state_dict(3)
        restored = HostEngramOptimizer(controller.tables, edp, torch.device("cpu"))
        dense = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
        restored_optimizer = HostEngramAdamW(dense, restored, restored.grad_norm)
        restored_optimizer.load_external_state(root / "optimizer")
        assert restored.states["active"].step_count == 0
        restored_optimizer.refresh_param_groups()
        torch.testing.assert_close(restored.states["active"].state_dict(3), saved, rtol=0, atol=0)
        restore_marker = (root / "optimizer" / "state.json").read_text()
        with pytest.raises(OSError, match="simulated owner write failure"):
            if rank == 1:
                with patch("torch.save", side_effect=OSError("simulated owner write failure")):
                    controller.save(root / "optimizer")
            else:
                controller.save(root / "optimizer")
        assert (root / "optimizer" / "state.json").read_text() == restore_marker
        restored_optimizer.load_external_state(root / "optimizer")
        restored_optimizer.refresh_param_groups()
        torch.testing.assert_close(restored.states["active"].state_dict(3), saved, rtol=0, atol=0)
        table.hash_fingerprint = "different"
        with pytest.raises(ValueError, match="fingerprint"):
            restored_optimizer.load_external_state(root / "optimizer")

        frozen = TrainableHostEmbedding(original.clone(), 7, ep, "frozen", requires_grad=False)
        assert not frozen(rows).requires_grad
        table.weight.requires_grad_(False)
        assert not table(rows).requires_grad
        restored.synchronize()
        assert restored.grad_norm() == 0
        restored.step(lr=0.1, betas=(0.9, 0.99), eps=1e-8)
        assert restored.states["active"].step_count == 1
    finally:
        dist.destroy_process_group()


def test_trainable_host_engram_ep2_edp2_zero_access_ga_and_skip(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_gradient_worker, (tmp_path,), nprocs=4)


def test_host_engram_step_clears_skipped_and_failed_windows():
    parameter = torch.nn.Parameter(torch.ones(1))
    table = TrainableHostEmbedding(
        torch.zeros(3, 2, dtype=torch.bfloat16), 3, None, "step", requires_grad=True,
    )
    sparse = HostEngramOptimizer({"table": table}, None, torch.device("cpu"))
    dense = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.01)

    def validate_and_clip():
        sparse.synchronize()
        norm = torch.linalg.vector_norm(torch.stack((parameter.grad.norm(), sparse.grad_norm())))
        if not norm.isfinite():
            raise FloatingPointError("Non-finite combined norm.")
        coefficient = (0.5 / (norm + 1e-6)).clamp(max=1).item()
        parameter.grad.mul_(coefficient)
        sparse.scale_gradients(coefficient)
        return norm

    wrapped = HostEngramAdamW(dense, sparse, validate_and_clip)
    scheduler = torch.optim.lr_scheduler.StepLR(wrapped, step_size=1, gamma=0.5)
    wrapped.zero_grad()
    (parameter + table(torch.tensor([0])).float().sum()).backward()
    wrapped.zero_grad()
    assert not table.pending_gradients and parameter.grad is None
    (parameter + table(torch.tensor([1])).float().sum() * float("inf")).backward()
    with pytest.raises(FloatingPointError, match="Non-finite combined"):
        wrapped.step()
    assert parameter.item() == 1 and not dense.state
    assert parameter.grad is None and not table.pending_gradients and sparse.gradients is None
    assert sparse.states["table"].step_count == 0

    (parameter + table(torch.tensor([2])).float().sum()).backward()
    wrapped.step()
    scheduler.step()
    assert dense.param_groups[0]["lr"] == 0.05
    assert parameter.item() < 1 and dense.state
    assert sparse.states["table"].step_count == 1
    torch.testing.assert_close(table.weight[:2], torch.zeros(2, 2, dtype=torch.bfloat16))
    assert table.weight[2].lt(0).all()


def _joint_fixture(ep=None):
    parameter = torch.nn.Parameter(torch.ones(1))
    tables = {
        name: TrainableHostEmbedding(
            torch.zeros(3, 2, dtype=torch.bfloat16), 6 if ep is not None else 3, ep, name,
            requires_grad=True,
        )
        for name in ("a", "b")
    }
    sparse = HostEngramOptimizer(tables, None, torch.device("cpu"))
    dense = torch.optim.AdamW([parameter], lr=0.1)
    wrapped = HostEngramAdamW(dense, sparse, sparse.synchronize)

    parameter.grad = torch.ones_like(parameter)
    sparse.gradients = {name: (torch.tensor([0]), torch.ones(1, 2)) for name in tables}
    sparse.active_tables = set(tables)
    sparse.clipped = True
    return parameter, sparse, dense, wrapped


@pytest.mark.parametrize("fault", ["gradient", "row", "slot", "allocation"])
def test_joint_preflight_rejects_before_writes(monkeypatch, fault):
    parameter, sparse, dense, wrapped = _joint_fixture()
    if fault == "gradient":
        sparse.gradients["b"][1].fill_(float("inf"))
    elif fault == "row":
        sparse.gradients["b"][0].fill_(3)
    elif fault == "slot":
        sparse.states["b"].slots[0] = 999
    else:
        def fail_allocation(_width):
            raise MemoryError("moment block allocation failed")
        monkeypatch.setattr(sparse.states["b"], "_allocate_block", fail_allocation)

    expected_slots = sparse.states["b"].slots.copy()
    with pytest.raises((FloatingPointError, ValueError, MemoryError)):
        wrapped.step()
    assert parameter.item() == 1 and not dense.state and parameter.grad is None
    assert sparse.states["b"].slots == expected_slots
    assert not sparse.states["a"].slots
    assert all(state.step_count == 0 and not state.moments for state in sparse.states.values())
    assert all(not table.weight.any() and not table.gradients_closed for table in sparse.tables.values())
    assert sparse.gradients is None and not sparse.update_failed


@pytest.mark.parametrize("fault", ["dense", "first_table", "second_table"])
def test_joint_post_write_failure_requires_restart(monkeypatch, tmp_path, fault):
    parameter, sparse, dense, wrapped = _joint_fixture()
    if fault == "dense":
        update = dense.step
        def fail_after_dense():
            update()
            raise RuntimeError("injected dense failure")
        monkeypatch.setattr(dense, "step", fail_after_dense)
    else:
        def fail_sparse(*args, **kwargs):
            raise RuntimeError("injected sparse failure")
        target = "a" if fault == "first_table" else "b"
        monkeypatch.setattr(sparse.states[target], "_apply_step", fail_sparse)

    with pytest.raises(RuntimeError, match="Restart from a complete checkpoint") as error:
        wrapped.step()
    assert "injected" in str(error.value.__cause__)
    assert parameter.item() < 1 and dense.state[parameter]["step"] == 1
    assert sparse.states["a"].step_count == int(fault == "second_table")
    assert sparse.states["b"].step_count == 0
    assert sparse.tables["a"].weight.any() == (fault == "second_table")
    wrapped.zero_grad()
    with pytest.raises(RuntimeError, match="Restart from a complete checkpoint"):
        wrapped.step()
    with pytest.raises(RuntimeError, match="Restart from a complete checkpoint"):
        wrapped.save_external_state(tmp_path)
    assert dense.state[parameter]["step"] == 1


def _joint_fault_worker(rank, root):
    dist.init_process_group(
        "gloo", init_method=(root / "joint-fault-gloo").as_uri(), rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        parameter, sparse, dense, wrapped = _joint_fixture(dist.group.WORLD)
        if rank == 1:
            sparse.gradients["b"][0].fill_(3)
        with pytest.raises(ValueError, match="row IDs"):
            wrapped.step()
        assert parameter.item() == 1 and not dense.state and not sparse.states["a"].moments

        parameter, sparse, dense, wrapped = _joint_fixture(dist.group.WORLD)
        if rank == 1:
            def fail(*args, **kwargs):
                raise ValueError("injected second-table write failure")
            sparse.states["b"]._apply_step = fail
        with pytest.raises(RuntimeError, match="Restart from a complete checkpoint") as error:
            wrapped.step()
        assert "second-table" in str(error.value.__cause__)
        assert sparse.update_failed and dense.state[parameter]["step"] == 1
        assert sparse.states["a"].step_count == 1
        assert sparse.states["b"].step_count == int(rank == 0)

        parameter, sparse, dense, wrapped = _joint_fixture(dist.group.WORLD)
        sparse.zero_grad()
        if rank == 1:
            sparse.tables["b"].pending_gradients.append((torch.tensor([6]), torch.ones(1, 2)))
        with pytest.raises(ValueError, match="row IDs"):
            wrapped.step()
        assert parameter.item() == 1 and not dense.state

        parameter, sparse, dense, wrapped = _joint_fixture(dist.group.WORLD)
        if rank == 1:
            update = dense.step

            def fail_after_dense():
                update()
                raise RuntimeError("injected dense failure on rank 1")

            dense.step = fail_after_dense
        with pytest.raises(RuntimeError, match="Restart from a complete checkpoint") as error:
            wrapped.step()
        assert "injected dense failure on rank 1" in str(error.value.__cause__)
        assert sparse.update_failed and dense.state[parameter]["step"] == 1
        assert all(state.step_count == 0 for state in sparse.states.values())
    finally:
        dist.destroy_process_group()


def test_joint_failure_propagates_to_both_ranks(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_joint_fault_worker, (tmp_path,), nprocs=2)
