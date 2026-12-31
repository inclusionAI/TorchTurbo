---
name: torchturbo-code-review
description: Review TorchTurbo pull requests, commits, patches or local changes. Use for pre-merge checks, re-reviewing fixes and checking a change before handoff, especially across model, operator, distributed training and checkpoint boundaries.
metadata:
  short-description: Review TorchTurbo changes and verify fixes
---

# TorchTurbo code review

Start with [AGENTS.md](../../../AGENTS.md). For a review request, report findings
without editing files. For a self-check, apply the same checks to the final diff.
Choose the sections that match the change and the supported configurations.

## Establish the scope

1. For a PR, verify the base branch and head SHA. Review the full diff from
   the merge base to the head. For local work, include staged, unstaged and
   relevant untracked files. Separate prerequisite changes from the patch.
2. On a re-review, compare the previous and current heads. Replay the original
   failing case on the current code even if the comment is outdated.
   Revisit a deferred item only when its scope or evidence has changed.
3. Trace each changed value from its producer to all affected consumers.
   Find the first point where behavior diverges from the contract. Check other
   callers of that path, including those outside the diff. For a shared change,
   identify an existing caller whose behavior must stay the same.

## Model and framework integration

- Use the [model layout](../../../README.md#model) and
  [new model guide](../../../README.md#adding-a-new-model). Compare the upstream
  model revision, the local base implementation and the patched execution path.
  Prefer hooks in `model.py` and device patches in `npu.py` or `gpu.py` to keep
  `modeling_*.py` faithful to upstream. Explain any required semantic difference.
- Choose a sibling model with the same behavior. Compare its call sites and
  tensor contracts before recommending reuse. Look under `src/torchturbo/` in
  `models/modules/` and `ops/`. Keep model-specific assumptions local.
- Inspect the effective plan after runtime overrides to `parallel_plan.py`
  defaults. Verify which modules it matches. Check that patches survive
  module replacement, hooks are registered once and runtime buffers are
  rebuilt after materialization or restore. Direct weight access can bypass
  sharding hooks or an active PEFT adapter.
- Trace a real batch through the launcher, template, collator and model.
  Check automatic template selection as well as explicit selection. Inspect
  token boundaries, positions, shifted labels and loss weights. Check for
  repeated registration or state leaking into a second model instance.
- For new or changed settings, consult the [configuration guide](../torchturbo-add-config/SKILL.md).
  Compare omitted values with explicit zero or false where supported.
  Check for a late framework override before the final consumer.

## Operator dispatch

Use the [operator guide](../torchturbo-add-op/SKILL.md) and its
[integration checks](../torchturbo-add-op/references/integration-workflow.md#7-add-focused-tests).
Trace the public call through resolution to the implementation that runs.
Check the native path too. A model-side flag or direct vendor import can
bypass a registered provider.

- Compare startup validation with the effective provider under per-op overrides
  and call-site `impl=`. For example, the global policy alone cannot establish
  whether a particular op uses a fused kernel. Check dependencies separately.
- Compare the public contract with the model's actual inputs. Distinguish an
  issue reachable only through direct calls from a training regression.
  Check that any numerical recovery path uses the same valid entries as the
  kernel and the backward pass.

## Distributed training and gradients

- **Packing and SP.** Run two unequal samples separately and packed, with a
  shard boundary inside one sample. Use deterministic inputs and change only
  the first sample. Check that the second sample's positions, history and
  attention remain isolated. Verify which fields are sliced by
  `get_sequence_parallel_input_slicing_spec()` and which describe the global
  valid prefix. Check the padded tail and cross-sample label boundaries.
- **Causality.** Derive visible keys for the first and last local query from
  sample positions. An explicit query offset and a right-aligned key prefix
  can both work. For the latter, verify that the prefix ends at the last local
  query. Perturb a future token and verify that earlier outputs do not change.
  Include a partial block when keys are compressed.
- **FSDP, SP and EP.** Compare collective groups, order and tensor sizes in
  forward, recomputation and backward. Include a rank with no valid tokens
  or no tokens routed to its experts. Check that recomputation sees the
  original state and buffers are reused only after the last consumer finishes.
- **Loss scaling.** Derive each loss term's mask, denominator and gradient
  contribution over one optimizer step. Account for SP replicas, data-parallel
  reductions and gradient accumulation. With a global token mean, ranks with
  1 and 3 tokens and local means of 2 and 6 should yield 5. Check auxiliary
  objectives independently, including detached targets and zero valid rows.
- **Numerical checks.** Match weights, inputs, precision and randomness.
  Reassemble shards before comparing valid logits, parameter gradients and
  one optimizer update against an independent reference. Distinguish missing,
  zero and non-finite gradients. Check that frozen parameters stay unchanged
  and intended trainable projections still update.

## Checkpoints and export

- Inspect exported keys, shapes, layouts, dtypes and configuration together.
  Load the artifact with its intended external consumer. A matching local
  loader can hide a writer bug. Fix malformed output at the writer and test
  supported legacy input separately.
- Check which checkpoint the framework finally selects. Exercise a fresh
  output directory, automatic selection with existing checkpoints and an
  explicitly selected earlier checkpoint where supported. Verify that
  validation covers the checkpoint actually loaded.
- Compare uninterrupted training with the first update after resuming an
  intermediate checkpoint. Use the same next batch, total schedule and a
  nonzero learning rate. Check optimizer state, scheduler, step and parameters.

## Verify and report

Start with the smallest reproducer and an unaffected control. For a fix, check
that the old failure is caught and the corrected result matches the contract.
For a refactor, compare before and after on the same inputs. Reuse existing
tests and add coverage only for distinct failure modes when implementing a fix.

Group findings by root cause and order them by impact. Give a current file
and line, trigger, observable consequence, proposed fix location and regression
check. For structural recommendations, name the reusable interface and the
call sites that would change. If no concrete issues remain, say so.

Report commands, results and remaining gaps. For numerical comparisons give
the device, topology, precision, tolerance and worst error. Distinguish
static reasoning, simulated providers and CPU multi-process tests from runs
on the target hardware.
