# R3 Routing Replay Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans in the current checkout. Steps use checkbox syntax for tracking.

**Goal**

Replay rollout expert choices in packed TorchTurbo RL with current-model weights.

**Architecture**

Prepare and shard token-aligned IDs in the RL adapter. Validate the whole call before model execution, install per-layer runtime inputs through backward and choose logical IDs before dispatcher formatting.

**Tech Stack**

PyTorch, FSDP2, Ulysses, OmegaConf.

**Spec**

[Approved design](../specs/2026-12-15-r3-migration-design.md)

## Global Constraints

- Work on `support-r3-train` in TorchTurbo only. No worktree, commit or push.
- Write regression cases before implementation. Only check syntax with Python compile and PyYAML safe_load. Do not run tests.
- Keep the current four router outputs, loss normalization, masks and checkpoint behavior.

## Review Focus

- Distinguish a singleton token from a singleton batch.
- Keep expert 255 valid when widening uint8 for padding.
- Preserve pre-softmax probability mass and compact ID/weight pairing.
- Restore runtime after errors and exclude extra prediction layers.
- Propagate a second-microbatch failure before any rank enters forward.

---

### Task 1. Configuration and packed inputs

- [x] Add parser, YAML and enum cases in `tests/engine/{test_args,test_config,test_engine_config_loading}.py` and token alignment cases in `tests/adapters/rl/test_replay_data.py`.
- [x] Register `moe.routing_replay_mode` in `engine/{args,config}.py` and `scripts/runs/config_example.yaml`. Default to disabled. Allow observe and replace.
- [x] In `adapters/rl/{sp,packed}.py` and `engine/core.py`, pad to backend length, slice dim 0 and move `rollout_expert_ids` to context. Check singleton and uint8 input.

### Task 2. Router and model mapping

- [x] Add `tests/models/test_moe_replay.py` for selected scores, gradients, diagnostics and invalid IDs. Extend `test_moe_adapter_config.py` for dense prefixes and MTP exclusion.
- [x] Implement `replay_expert_ids`, `replay_mode`, `replay_validated` in `models/modules/moe/{utils,router,moe_layer}.py`. Match rate for [0,1] vs [3,1] must be 0.5.
- [x] Set `replay_layer_index` in `models/{bailing_hybrid,deepseek_v4}/parallel_plan.py`. Bailing VL reuses the hybrid plan.

### Task 3. Packed execution and distributed validation

- [x] Add `tests/engine/test_multimodal_replay.py` for image tokens, activation recomputation, metrics, cleanup and rank-local failure. Supply config in partial engine fixtures.
- [x] Implement call-wide validation in `engine/routing_replay.py`. Return validated local tensors and mapped layers. Reduce failure flags once when enabled.
- [x] Use `TorchTurboEngine._prepare_rl_moe_runtime` in both packed entry points in `engine/core.py`. Restore runtime after each microbatch and collect successful training observations only.
- [x] Compile changed Python sources in memory and parse the example YAML. Expect no syntax errors.

## Implementation Record

- The packed adapter preserves input order through SP. Batch validation checks the original prefix and complete decoder coverage before forward, including partially replaced models.
- Both entry points reuse validated local IDs. The engine consumes only replay metrics, leaving AUX and z-loss metrics on the router.
- Python compilation covered 12 source files and 11 test files. PyYAML parsed the example configuration. No test cases or distributed jobs ran.
