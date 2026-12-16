# Dataset plugins

A plugin may provide raw records, a finite prepacked dataset, or a training
stream. TorchTurbo does not import a plugin's storage or packing dependencies.

```python
from typing import Any

from torchturbo.engine.plugins import DatasetPlugin, DatasetPrepareContext, register_plugin

@register_plugin("my_data")
class MyDataPlugin(DatasetPlugin):
    def dataset_names(self) -> list[str]:
        return ["my_data"]

    def dataset_info(self, name: str) -> dict:
        return {}

    def provides_dataset(self, name: str) -> bool:
        return True

    def build_dataset(self, name: str, ctx: DatasetPrepareContext) -> tuple:
        return build_my_dataset(self.config), None

    def get_dataloader(self, dataset: Any) -> Any:
        return dataset.make_loader()

    def save_state(self, dataset: Any, checkpoint_dir: str, global_step: int) -> None:
        dataset.save_state(checkpoint_dir, global_step)

    def load_state(self, dataset: Any, checkpoint_dir: str) -> None:
        dataset.load_state(checkpoint_dir)

    def close(self, dataset: Any) -> None:
        dataset.close()
```

`get_dataloader(dataset)` is optional. Its default returns `None` and keeps the
framework's dataloader, so finite prepack plugins do not need to change.
Returning a loader selects plugin-owned sampling, packing, and resume state;
implement `save_state` and `load_state`, and `close` if workers need cleanup.
The loader must yield trainer-ready batches. Construct it lazily without
reading records or starting producers so resume can restore the cursor first.
The dataset may be any PyTorch-compatible dataset; it needs no TorchTurbo base
class or state methods. The plugin can store its runtime inside the dataset or
manage it elsewhere. The adapter bridge routes and constructs the dataset.
The trainer receives the plugin instance and creates its loader once before
Swift initializes the collator. It calls the plugin's state hooks directly
with the training dataset; the bridge holds no loader or read position.

Use a positive `max_steps` for a stream. Disable native Swift packing in the
launch arguments; the trainer also clears template packing before base initialization.

If `labels[i]` already holds the target for logit `i`, set `labels_shifted=True`
on the batch. Mark ignored positions, including padding and any cross-sample
targets, with `-100` before the trainer counts tokens. A supervised EOS at the
last position of a packed sample contributes to the main loss. MTP shifts
these targets only within each sample. With the flag omitted, the backend
applies the usual next-token shift.

The Swift adapter restores the stream before the first read and disables trainer
batch skipping. On every rank, `DatasetCheckpointCallback` saves the cursor in
Swift's `state.last_model_checkpoint` at `on_save`. Model-only exports skip this
hook. The adapter closes the stream even if training fails. Include both model
and data state when publishing a resumable checkpoint. Asynchronous uploads
still need their own coordination.

For distributed streams, keep `average_tokens_across_devices=True`. Transformers
counts valid labels across all microbatches and ranks. TorchTurbo handles SP
replication, so Accelerate's non-data-parallel size must be one. An individual
rank may have no targets. A complete step with no global targets is rejected
before forward.

Use `--tt_plugin /path/plugin.py:/path/data.yaml --dataset my_data` to bind a
configuration file. Existing AntLLM and AntVL launch commands keep this form.
All TorchTurbo plugins are injected through `--tt_plugin`; the decorator only
marks the plugin class for the file loader. `PluginManager` imports the file,
creates the configured instance, and passes it to the matching consumer.
No process-global class registry or implicit plugin loading is needed.

Mixed datasets opt into grouped loss reporting by declaring at least two active
sources in their metadata.

```python
def dataset_info(self, name: str) -> dict:
    return {"loss_groups": ("text", "multimodal")}

# Each packed row belongs to one declared source.
batch = {"dataset_name": "text", "input_ids": ..., "labels": ...}
```

The Swift bridge initializes the engine's fixed group schema before building
the dataset. All ranks must declare the same names in the same order, including
ranks with no valid targets for a source. The engine consumes `dataset_name`
before model forward; the backend returns detached CE sums and valid-target
counts from the same labels used by regular or chunked CE. Token weights from
`loss_scale` follow the CE calculation; the denominator is the valid-target
count, not the sum of weights.

`TorchTurboStepCallback` resets metrics at training start and calls `finish_step`
after each accumulation cycle. It advances profiling or memory snapshots at
the same boundary when enabled.
The engine's `MetricTracker` reduces grouped statistics once per optimizer step.
Plugins do not receive the engine or supply trainer callbacks.
AntVL lists sources with positive sampling ratios in YAML order. Ordinary
JSONL, AntLLM prepack and single-source datasets skip grouped CE statistics,
collectives and both per-source log keys, even if a batch has `dataset_name`.
For a configured mix, all ranks participate even when a step samples only one
source or a rank has no records.

| Metric | Value for one optimizer step |
| --- | --- |
| `mtp_loss/main` | Main-head CE sum across all sources divided by the valid target count |
| `loss_token_mean/<source>` | Main-head CE sum for this source divided by its valid target count |
| `loss_pack_mean/<source>` | Mean of pack-level CE means for this source, counting packs with positive CE and valid targets |

The trainer's `loss` is unchanged. In older logs, `loss_megatron/<source>` or
`loss_per_token/<source>` corresponds to `loss_token_mean/<source>`, and
`loss/<source>` corresponds to `loss_pack_mean/<source>`.
Each complete pack contributes once across sequence
parallel replicas. A missing source contributes no value for that step. Logs
average the completed steps that contributed to each metric.
