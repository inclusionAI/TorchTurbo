"""Compare sharded MTP training to an unsharded model with explicit detaches."""

import sys
from copy import deepcopy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend, FSDPModule
from torchturbo.engine.config import EngineConfig
from torchturbo.ops import get_or_create_ops
from torchturbo.parallel import FSDPParallelPlan, FSDPPlanSpec
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.utils.torch_utils import torch_version

from .test_mtp_loss import _PredictorModel


def _assert_gradients_match(model, reference):
    for name, param in model.named_parameters():
        actual = param.grad.full_tensor() if param.grad is not None else None
        torch.testing.assert_close(actual, reference.get_parameter(name).grad, msg=name)


def _compare_accumulated_gradients(chunked, use_reentrant, head_reshard_after_forward, runtime):
    torch.manual_seed(22)
    model = _PredictorModel()
    standalone_head = head_reshard_after_forward is not None
    if not standalone_head:
        # Leave the head in the root unit instead of carving out a resident tail.
        model.get_output_embeddings = lambda: None
    reference = deepcopy(model)
    config = EngineConfig.from_dict({
        "mixed_precision": "fp32",
        "mtp": {"enabled": True, "detach_heads": True, "loss_scaling_factor": 0.4},
        "loss_chunk": {"enabled": chunked, "chunk_size": 2},
        "activation_checkpointing": {"enabled": True, "use_reentrant": use_reentrant},
    })
    backend = FSDP2Backend(config, runtime)
    checkpointed = FSDPPlanSpec(standalone_world_shard=True, activation_checkpoint=True)
    plan = FSDPParallelPlan(
        sp_size=2, plan={"embed": checkpointed, "backbone": checkpointed, "mtp": checkpointed}
    )
    model = backend.finalize_model_load(backend.prepare_model(model, plan))
    assert isinstance(model.lm_head, FSDPModule) is standalone_head
    if standalone_head:
        model.lm_head.set_reshard_after_forward(head_reshard_after_forward)

    backbone_calls = []
    model.backbone[0].register_forward_pre_hook(lambda module, _: backbone_calls.append(module))

    ids = torch.tensor([[1, 2, 3, 4, 6, 1]])
    # Scale the accumulated gradients so both parameter groups require clipping.
    batches = [(torch.tensor([[1, 4, -100, 2, 5, 3]]), 0.25), (ids, 32.0)]
    for index, (labels, scale) in enumerate(batches):
        backbone_calls.clear()
        model.set_requires_gradient_sync(index == len(batches) - 1)
        loss = backend.compute_loss(model, dict(input_ids=ids, labels=labels))
        assert len(backbone_calls) == 1

        expected = reference(ids, labels=labels, detach_draft=True).loss

        # The trainer restores the SP factor before FSDP averages both ranks.
        torch.testing.assert_close(loss * plan.sp_size, expected)
        (loss * plan.sp_size * scale).backward()
        assert len(backbone_calls) == 2
        (expected * scale).backward()

    _assert_gradients_match(model, reference)

    main_params = [p for name, p in reference.named_parameters() if not name.startswith("mtp.")]
    main_norm = torch.nn.utils.clip_grad_norm_(main_params, max_norm=1.0)
    mtp_norm = torch.nn.utils.clip_grad_norm_(reference.mtp.parameters(), max_norm=1.0)
    assert main_norm > 1.0 and mtp_norm > 1.0
    norm = backend.clip_grad_norm_(model.parameters(), max_norm=1.0, model=model)
    torch.testing.assert_close(norm, main_norm)
    _assert_gradients_match(model, reference)


def _run(rank, init_file):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init_file, rank=rank, world_size=2, timeout=timedelta(seconds=60),
    )
    try:
        runtime = CpuRuntime()
        get_or_create_ops(device_runtime=runtime)
        for use_reentrant in (False, True):
            for head_reshard_after_forward in (None, False, True):
                _compare_accumulated_gradients(
                    False, use_reentrant, head_reshard_after_forward, runtime
                )
            _compare_accumulated_gradients(True, use_reentrant, False, runtime)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_gloo_available() or torch_version() < (2, 10, 0),
    reason="CPU FSDP requires Gloo and torch >= 2.10",
)
def test_detached_mtp_with_fsdp_sp_and_no_sync(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_run, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
