"""Unit & regression tests for SelectiveHybridAdamW and CPUOffloadConfig."""

import pytest
import torch

from torchturbo.engine.backends.fsdp2.config import CPUOffloadConfig, CPUOffloadMode
from torchturbo.engine.backends.fsdp2.optimizers.adamw import SelectiveHybridAdamW
from torchturbo.runtime import TurboDevice, get_device_runtime


def test_cpu_offload_config_selective_hybrid_validation():
    cfg = CPUOffloadConfig(
        enabled=True,
        mode="selective_hybrid",
        offload_ratio=0.15,
        cpu_adam_threads=8,
        offload_grads=True,
    )
    assert cfg.enabled is True
    assert cfg.mode is CPUOffloadMode.SELECTIVE_HYBRID
    assert cfg.offload_ratio == pytest.approx(0.15)
    assert cfg.cpu_adam_threads == 8
    assert cfg.offload_grads is True

    with pytest.raises(ValueError, match="offload_ratio"):
        CPUOffloadConfig(enabled=True, mode="selective_hybrid", offload_ratio=0.0)
    with pytest.raises(ValueError, match="cpu_adam_threads"):
        CPUOffloadConfig(enabled=True, mode="selective_hybrid", cpu_adam_threads=0)


def test_selective_hybrid_adamw_matches_native_adamw_and_checkpoints_cpu():
    torch.manual_seed(42)
    runtime = get_device_runtime()
    dev = runtime.device

    # Build 4 parameters mimicking deep layers + dense params
    p0_ref = torch.randn(32, 64, device=dev, dtype=torch.float32, requires_grad=True)
    p1_ref = torch.randn(4, 32, 64, device=dev, dtype=torch.float32, requires_grad=True)
    p2_ref = torch.randn(4, 32, 64, device=dev, dtype=torch.float32, requires_grad=True)
    p3_ref = torch.randn(64, device=dev, dtype=torch.float32, requires_grad=True)
    ref_params = [p0_ref, p1_ref, p2_ref, p3_ref]

    hyb_params = [p.detach().clone().requires_grad_(True) for p in ref_params]
    names = {
        hyb_params[0]: "model.layers.0.attention.q_proj.weight",
        hyb_params[1]: "model.layers.22.mlp.experts.fc1_linear.weight",
        hyb_params[2]: "model.layers.23.mlp.experts.fc1_linear.weight",
        hyb_params[3]: "model.norm.weight",
    }

    opt_ref = torch.optim.AdamW(ref_params, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    opt_hyb = SelectiveHybridAdamW(
        [{"params": hyb_params}],
        lr=1e-3,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        device_runtime=runtime,
        offload_ratio=0.5,
        cpu_adam_threads=4,
        offload_grads=True,
        param_names=names,
    )
    assert len(opt_hyb.get_offloaded_param_set()) >= 1

    # Run 5 steps with identical gradients and global grad-norm clipping (max_norm=1.0)
    for step_i in range(5):
        grads = [torch.randn_like(p) * 2.0 for p in ref_params]
        for p_r, p_h, g in zip(ref_params, hyb_params, grads):
            p_r.grad = g.clone()
            p_h.grad = g.clone()

        # Reference clip + step
        ref_norm = torch.nn.utils.clip_grad_norm_(ref_params, max_norm=1.0)
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        # Hybrid drain + exact norm combination + clip + step
        opt_hyb.drain_ready_grads()
        _, offload_dp_norm = opt_hyb.get_offloaded_grad_norms(
            edp_mesh=None, grad_scale=1.0, norm_type=2.0
        )
        gpu_grads = [p.grad for p in hyb_params if p.grad is not None]
        terms = []
        if gpu_grads:
            terms.append(torch.linalg.vector_norm(torch.stack([g.norm() for g in gpu_grads])))
        if offload_dp_norm is not None:
            terms.append(offload_dp_norm)
        hyb_norm = torch.linalg.vector_norm(torch.stack(terms))
        torch.testing.assert_close(hyb_norm, ref_norm, rtol=1e-5, atol=1e-5)

        clip_coef = float(torch.clamp(1.0 / (hyb_norm + 1e-6), max=1.0).item())
        for g in gpu_grads:
            g.mul_(clip_coef)
        opt_hyb.set_offloaded_grad_scaling(edp_mesh=None, moe_grad_scale=1.0, clip_coef=clip_coef)
        opt_hyb.step()
        opt_hyb.wait_pending_cpu_step()
        opt_hyb.zero_grad(set_to_none=True)

        for p_r, p_h in zip(ref_params, hyb_params):
            torch.testing.assert_close(p_h, p_r, rtol=1e-5, atol=1e-6)

    # Checkpoint state_dict / load_state_dict round-trip
    sd = opt_hyb.state_dict()
    resumed_params = [p.detach().clone().requires_grad_(True) for p in hyb_params]
    resumed_names = {
        resumed_params[i]: names[hyb_params[i]] for i in range(len(resumed_params))
    }
    opt_resumed = SelectiveHybridAdamW(
        [{"params": resumed_params}],
        lr=1e-3,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        device_runtime=runtime,
        offload_ratio=0.5,
        cpu_adam_threads=4,
        offload_grads=True,
        param_names=resumed_names,
    )
    opt_resumed.load_state_dict(sd)

    # One more step on both original and resumed hybrid optimizers must match exactly
    g_next = [torch.randn_like(p) for p in hyb_params]
    for p1, p2, g in zip(hyb_params, resumed_params, g_next):
        p1.grad = g.clone()
        p2.grad = g.clone()
    opt_hyb.step()
    opt_hyb.wait_pending_cpu_step()
    opt_resumed.step()
    opt_resumed.wait_pending_cpu_step()
    for p1, p2 in zip(hyb_params, resumed_params):
        torch.testing.assert_close(p2, p1, rtol=1e-6, atol=1e-6)
