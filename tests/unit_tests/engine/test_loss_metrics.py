"""Dataset loss reporting across packs, steps, and DP/SP replicas."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from torchturbo.engine.metrics import MetricTracker


def _tracker(device="cpu"):
    tracker = MetricTracker(device)
    tracker.set_loss_groups(("new_sft_data", "nlp_sft", "unused"))
    return tracker


def _report(tracker, **logs):
    def unexpected_gather(value):
        raise AssertionError("Step losses have already been reduced across ranks")

    tracker.report(logs, unexpected_gather)
    return logs


def test_token_weighted_and_pack_weighted_losses_preserve_trainer_loss():
    tracker = _tracker()
    for source, loss_sum, tokens in (
        ("new_sft_data", 2, 1), ("new_sft_data", 18, 3), ("nlp_sft", 6, 2),
    ):
        tracker.record_loss(source, torch.tensor([loss_sum, tokens]), sp_rank=0)
    tracker.finish_step()
    assert all(not value.requires_grad for value in tracker.totals.values())
    metrics = _report(tracker, loss=7.5)
    assert metrics.pop("loss") == 7.5
    assert set(metrics) == {
        "mtp_loss/main", "loss_token_mean/new_sft_data", "loss_pack_mean/new_sft_data",
        "loss_token_mean/nlp_sft", "loss_pack_mean/nlp_sft",
    }
    assert metrics["mtp_loss/main"] == pytest.approx(26 / 6)
    assert metrics["loss_token_mean/new_sft_data"] == 5
    assert metrics["loss_pack_mean/new_sft_data"] == 4
    assert metrics["loss_token_mean/nlp_sft"] == 3
    assert metrics["loss_pack_mean/nlp_sft"] == 3


def test_step_boundaries_missing_sources_and_interrupted_step():
    tracker = _tracker()
    for loss_sum, tokens in ((2, 1), (18, 3)):
        tracker.record_loss("nlp_sft", torch.tensor([loss_sum, tokens]), sp_rank=0)
        tracker.finish_step()
    logs = _report(tracker)
    assert logs["mtp_loss/main"] == 4  # Mean of step means, not 20 / 4.
    assert logs["loss_token_mean/nlp_sft"] == logs["loss_pack_mean/nlp_sft"] == 4
    assert "loss_token_mean/new_sft_data" not in logs
    assert "loss_pack_mean/new_sft_data" not in logs
    tracker.record_loss("nlp_sft", torch.tensor([100, 1]), sp_rank=0)
    tracker.clear()
    tracker.finish_step()
    assert _report(tracker) == {}
    tracker.record_loss("nlp_sft", torch.tensor([0, 0]), sp_rank=0)
    tracker.finish_step()
    assert _report(tracker) == {}


def test_zero_loss_pack_with_valid_tokens_counts_toward_pack_mean():
    tracker = _tracker()
    tracker.record_loss("nlp_sft", torch.tensor([0.0, 2.0]), sp_rank=0)
    tracker.finish_step()

    assert _report(tracker) == {
        "mtp_loss/main": 0.0,
        "loss_token_mean/nlp_sft": 0.0,
        "loss_pack_mean/nlp_sft": 0.0,
    }


def test_reporting_ordinary_metrics_preserves_pending_packs():
    tracker = _tracker()
    tracker.record_loss("nlp_sft", torch.tensor([2.0, 1.0], requires_grad=True), sp_rank=0)
    tracker.record({"z_loss": torch.tensor(0.25)})
    logs = {}
    tracker.report(logs, lambda value: value.reshape(1))
    assert logs == {"z_loss": 0.25}

    tracker.record_loss("nlp_sft", torch.tensor([18, 3]), sp_rank=0)
    tracker.record_loss("nlp_sft", torch.tensor([18, 3]), sp_rank=1)
    tracker.finish_step()
    assert _report(tracker) == {
        "mtp_loss/main": 5.0, "loss_token_mean/nlp_sft": 5.0, "loss_pack_mean/nlp_sft": 4.0,
    }


def test_engine_step_lifecycle_discards_partial_metrics_and_preserves_schema():
    from torchturbo.engine.core import TorchTurboEngine

    engine = object.__new__(TorchTurboEngine)
    engine.config = SimpleNamespace(mfu=SimpleNamespace(enabled=False))
    engine.metric_tracker = _tracker()
    engine.metric_tracker.record_loss("nlp_sft", torch.tensor([100, 1]), sp_rank=0)
    engine.metric_tracker.record({"interrupted": torch.tensor(99.0)})

    engine.reset_metrics()
    assert engine.metric_tracker.loss_groups == ("new_sft_data", "nlp_sft", "unused")
    engine.metric_tracker.record_loss("nlp_sft", torch.tensor([2, 1]), sp_rank=0)
    engine.metric_tracker.record_loss("nlp_sft", torch.tensor([18, 3]), sp_rank=0)
    engine.finish_step()
    logs = {"loss": 7.5}
    engine.report_metrics(logs, lambda value: value.reshape(1))
    assert logs == {
        "loss": 7.5, "mtp_loss/main": 5.0,
        "loss_token_mean/nlp_sft": 5.0, "loss_pack_mean/nlp_sft": 4.0,
    }
    engine.finish_step()
    assert _report(engine.metric_tracker) == {}


@pytest.mark.parametrize("groups", [(), ("nlp_sft",)])
def test_unmixed_data_skips_reductions_and_drops_previous_mix(monkeypatch, groups):
    from torchturbo.engine.core import TorchTurboEngine

    engine = object.__new__(TorchTurboEngine)
    engine.config = SimpleNamespace(mfu=SimpleNamespace(enabled=False))
    engine.metric_tracker = _tracker()
    engine.metric_tracker.record_loss("nlp_sft", torch.tensor([2, 1]), sp_rank=0)
    engine.finish_step()
    engine.metric_tracker.record_loss("nlp_sft", torch.tensor([18, 3]), sp_rank=0)
    engine.metric_tracker.record({"z_loss": torch.tensor(0.25)})
    engine.metric_tracker.set_loss_groups(groups)
    assert engine.metric_tracker.loss_groups == ()

    def unexpected_reduce(*args, **kwargs):
        raise AssertionError("Ungrouped metrics must not start group collectives")

    monkeypatch.setattr(dist, "all_reduce", unexpected_reduce)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    engine.finish_step()
    logs = {"loss": 1.5}
    engine.report_metrics(logs, lambda value: value.reshape(1))
    assert logs == {"loss": 1.5, "z_loss": 0.25}


class _LossModel(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.head = torch.nn.Linear(3, 5, bias=False, device=weight.device)
        self.head.weight.data.copy_(weight)

    def get_lm_head(self):
        return self.head


def _check_sp_loss_statistics(rank, device, sp_group):
    from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
    from torchturbo.ops import get_or_create_ops
    from torchturbo.runtime.cpu import CpuRuntime
    from torchturbo.runtime.npu import NpuRuntime

    get_or_create_ops(device_runtime=NpuRuntime() if device.type == "npu" else CpuRuntime())
    generator = torch.Generator().manual_seed(71)
    hidden = torch.randn(1, 8, 3, generator=generator).to(device)
    weight = torch.randn(5, 3, generator=generator).to(device)
    labels = torch.tensor([[-100, 1, 2, 3, -100, -100, 4, 1]], device=device)
    expected_labels = torch.tensor([[1, 2, 3, -100, -100, 4, 1, -100]], device=device)
    expected_sum = F.cross_entropy(
        F.linear(hidden, weight).flatten(0, 1), expected_labels.flatten(), reduction="sum"
    )
    pack_tokens = expected_labels.ne(-100).sum()
    global_tokens = pack_tokens.clone()
    dist.all_reduce(global_tokens)
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.config = SimpleNamespace(
        mtp=SimpleNamespace(enabled=True, detach_heads=False),
        loss_chunk=SimpleNamespace(chunk_size=2),
    )
    for chunked in (False, True):
        results = []
        for collect in (False, True):
            local_hidden = hidden.chunk(2, dim=1)[rank % 2].contiguous().detach().requires_grad_()
            model = _LossModel(weight)
            outputs = SimpleNamespace(logits=model.head(local_hidden), mtp_logits=[model.head(local_hidden * 0.5)])
            total, components = backend._compute_lm_loss_with_sp(
                model=model, outputs=outputs, labels=labels,
                chunk_hidden_states=[local_hidden, local_hidden * 0.5] if chunked else None,
                sp_size=2, sp_group=sp_group, sp_rank=rank % 2,
                num_items_in_batch=global_tokens, mtp_loss_scaling_factor=0.1,
                cu_seq_lens=torch.tensor([0, 4, 8], dtype=torch.int32, device=device),
                collect_loss_stats=collect,
            )
            total.backward()
            results.append((total.detach(), local_hidden.grad, model.head.weight.grad))
            if collect:
                torch.testing.assert_close(outputs.loss_stats[0], expected_sum)
                assert outputs.loss_stats[1].item() == pack_tokens.item() == 5
                torch.testing.assert_close(components[0], expected_sum / pack_tokens)
                assert len(components) == 2
                assert not outputs.loss_stats.requires_grad
        for baseline, measured in zip(results[0], results[1]):
            torch.testing.assert_close(baseline, measured, rtol=0, atol=0)


def _distributed_losses(rank, init_file, device_type):
    torch.set_num_threads(1)
    if device_type == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
    device = torch.device(device_type, rank) if device_type == "npu" else torch.device("cpu")
    dist.init_process_group(
        "hccl" if device_type == "npu" else "gloo",
        init_method=f"file://{init_file}", rank=rank, world_size=4,
        timeout=timedelta(seconds=120),
    )
    try:
        tracker = _tracker(device)
        source = "new_sft_data" if rank // 2 == 0 else "nlp_sft"
        packs = ((2, 1), (18, 3)) if rank // 2 == 0 else ((6, 2), (0, 0))
        for stats in packs:
            tracker.record_loss(source, torch.tensor(stats, device=device), sp_rank=rank % 2)
        tracker.finish_step()
        metrics = _report(tracker)
        assert metrics["mtp_loss/main"] == pytest.approx(26 / 6)
        assert metrics["loss_token_mean/new_sft_data"] == 5
        assert metrics["loss_pack_mean/new_sft_data"] == 4
        assert metrics["loss_token_mean/nlp_sft"] == 3
        assert metrics["loss_pack_mean/nlp_sft"] == 3
        assert "loss_token_mean/unused" not in metrics
        assert "loss_pack_mean/unused" not in metrics
        tracker.record_loss("nlp_sft", torch.tensor([4, 4], device=device), sp_rank=rank % 2)
        tracker.finish_step()
        metrics = _report(tracker)
        assert metrics["mtp_loss/main"] == 1
        assert "loss_token_mean/new_sft_data" not in metrics
        assert "loss_pack_mean/new_sft_data" not in metrics
        sp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        _check_sp_loss_statistics(rank, device, sp_groups[rank // 2])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device_type", ("cpu", "npu"))
def test_distributed_losses_with_disjoint_sources_and_sp_replicas(tmp_path, device_type):
    if device_type == "npu":
        pytest.importorskip("torch_npu")
        if torch.npu.device_count() < 4:
            pytest.skip("requires four NPUs")
    mp.spawn(_distributed_losses, args=(str(tmp_path / "init"), device_type), nprocs=4, join=True)


def _distributed_losses_with_empty_ranks(rank, init_file, device_type):
    torch.set_num_threads(1)
    if device_type == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
    device = torch.device(device_type, rank) if device_type == "npu" else torch.device("cpu")
    dist.init_process_group(
        "hccl" if device_type == "npu" else "gloo",
        init_method=f"file://{init_file}", rank=rank, world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        tracker = _tracker(device)
        for active_ranks in ((0, 1, 2), (1, 2, 3), (), (0, 1, 2, 3)):
            if rank in active_ranks:
                tracker.record_loss(
                    "nlp_sft", torch.tensor([rank + 1, 1], device=device), sp_rank=0
                )
            tracker.finish_step()
            assert all(value.device == device for value in tracker.totals.values())
            metrics = _report(tracker)
            if not active_ranks:
                assert metrics == {}
                continue
            expected = sum(active + 1 for active in active_ranks) / len(active_ranks)
            assert set(metrics) == {"mtp_loss/main", "loss_token_mean/nlp_sft", "loss_pack_mean/nlp_sft"}
            for value in metrics.values():
                assert value == pytest.approx(expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device_type", ("cpu", "npu"))
def test_distributed_losses_with_empty_ranks(tmp_path, device_type):
    if device_type == "npu":
        pytest.importorskip("torch_npu")
        if torch.npu.device_count() < 4:
            pytest.skip("requires four NPUs")
    mp.spawn(
        _distributed_losses_with_empty_ranks,
        args=(str(tmp_path / "init"), device_type), nprocs=4, join=True,
    )
