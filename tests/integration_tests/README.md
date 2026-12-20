# Integration Tests: End-to-End Correctness Verification

Provides end-to-end training correctness verification for CI/CD. It supports quickly validating the training pipeline by building randomly initialized small models on CPU, as well as validating real distributed training scenarios in an NPU environment, and checks numerical regressions by comparing against golden values.

## Key File Structure

```text
tests/integration_tests/
├── run_test.py                     # Python command-line entry point
├── suites.py                       # TestCase/TestSuite definitions, the TestCaseCatalog case list, and suite registration
├── workflow.py                     # IntegrationTestWorkflow (the end-to-end test workflow)
├── checkpoint_generator.py         # Deterministic small-model weight generation on CPU
├── metrics_comparer.py             # Metric extraction and comparison
├── assets/
│   ├── tokenizer/                  # Tokenizer, processor, and other configs used by small models
│   └── sft_test/                   # Datasets used by small models
└── cases/<model>/<case>/
    ├── config.yaml                 # Training configuration for the case
    └── golden_values_<platform>.json
```

Launch flow: `run_test.py` loads the test suites registered in `suites.py`, selects the target `TestSuite` by `--suite`, optionally narrows it to one platform with `--platform`, and hands it to `IntegrationTestWorkflow.run_suite(...)` in `workflow.py`. For each selected case, the workflow reads `cases/<path>/config.yaml` through `CaseConfig`; when no model path is configured in `TRAIN_ARGS`, it calls `CheckpointGenerator` (`checkpoint_generator.py`) to deterministically generate the initial model weights on CPU; it then launches the corresponding training framework through `torch.distributed.run`; after training completes, it calls `MetricsComparer.compare_run(...)` (`metrics_comparer.py`) in-process to extract the per-step `loss` and `grad_norm` from this run's TensorBoard logs, and either compares them against the golden baseline or updates the baseline according to the configuration.

## Numerical Verification

### Golden Value

A golden value is a set of reference metrics recorded from a confirmed successful training run. `MetricsComparer` extracts the per-step `loss` and `grad_norm` from TensorBoard and saves them as JSON.
Golden values are stored in the same directory as the case YAML, named `golden_values_cpu.json` and `golden_values_npu.json` per platform.

### Golden Value Configuration Switch

| Switch | Behavior |
| --- | --- |
| `UPDATE_GOLDEN: false`, `TestCase.compare=True` | Compare against the existing baseline step by step; fail if any step exceeds tolerance |
| `UPDATE_GOLDEN: true` | Atomically write the metrics collected in this run as the new baseline, without comparing against the old baseline |
| `UPDATE_GOLDEN: false`, `TestCase.compare=False` | Only run training and skip metric comparison |

After establishing a baseline, set `UPDATE_GOLDEN` back to `false` in the YAML and keep `compare=True` in the `TestCase`.

### atol / rtol

The numerical comparison combines an absolute tolerance and a relative tolerance. Each step must satisfy:
```text
abs(actual - golden) <= atol + rtol * abs(golden)
```
- `atol`: absolute tolerance, allows a fixed-size error, mainly used when the baseline value is close to 0.
- `rtol`: relative tolerance; `0.001` means 0.1%, and `0.1` means 10%.

For example, with `golden=2`, `atol=1e-5`, and `rtol=0.1`, the maximum allowed absolute error is `0.20001`. Tolerances are configured through `Metrics` and `MetricTolerance` in `TestCase.metrics` in `suites.py`.
The CPU case requires exact step-by-step agreement (`atol=0.0, rtol=0.0`); NPU cases use approximate tolerance comparison.

## Small Model Generation

To quickly validate new features or PRs end to end, you can use a randomly initialized small model: when no model path is configured in `TRAIN_ARGS` and `MODEL_ARGS` is set, `CheckpointGenerator` (`checkpoint_generator.py`) looks up the model class in the TorchTurbo registry, aligns the vocabulary size and special token IDs with the local tokenizer, initializes the model on CPU according to the configured architecture, and saves it as an unsharded Hugging Face checkpoint (including `model.safetensors.index.json`). Initialization uses `TRAIN_ARGS.seed`; as long as the model configuration, random seed, and dependency environment are fixed, the exact same initial weights are generated deterministically every time.

The core initialization logic of `CheckpointGenerator._init_cpu_model` is shown below:
```python
def _init_cpu_model(
    self,
    model_cls: type,
    config: Any,
    engine_config: Any,
    seed: int,
) -> nn.Module:
    import torch

    torch.manual_seed(seed)
    with (
        model_cls.init_context(config, engine_config=engine_config),
        torch.device("cpu"),
    ):
        model = model_cls._from_config(config)
    return model
```
This reuses the model's own `TurboModel.init_context` initialization flow to build real weights on CPU in float32 precision, without distributed sharding.

## cases

### Case Directories and YAML

Cases are grouped by `<model>/<scenario>`, for example `qwen3_5_moe/sft_2npu/`. Each directory contains a `config.yaml` and the `golden_values_<platform>.json` for the corresponding platform:
```yaml
UPDATE_GOLDEN: false

MODEL_ARGS:
  model_type: qwen3_5_moe
  text_config:
    hidden_size: 128
    num_hidden_layers: 2
    layer_types:
      - linear_attention
      - full_attention
    head_dim: 32
    ...
TRAIN_ARGS:
  model: null
  template: qwen3_5_nothink
  finetuning_type: full
  flash_attn: fa2
  max_steps: 10
  ...
ENGINE_CONFIG:
  backend: fsdp2
  mixed_precision: bf16
  parallel_plan:
    sp_size: 1
    ep_size: 1
  ...
LAUNCH_ARGS:
  nproc_per_node: 2
  nnodes: 1
  node_rank: 0
  master_addr: 127.0.0.1
  master_port: 29500
ENV_VARS:
  TOKENIZERS_PARALLELISM: 'false'
  HF_HUB_OFFLINE: '1'
  HF_DATASETS_OFFLINE: '1'
  HCCL_CONNECT_TIMEOUT: '7200'
  HCCL_EXEC_TIMEOUT: '7200'
  ...
```

The fields are described below:

| YAML field | Purpose |
| --- | --- |
| `MODEL_ARGS` | Architecture parameters for the randomly initialized small model; keep as `{}` when loading existing weights |
| `TRAIN_ARGS` | Arguments passed to the training framework: model path, tokenizer, steps, optimizer, etc. |
| `ENGINE_CONFIG` | TorchTurbo engine configuration: SP/EP, activation recomputation, chunked loss, MTP, etc. |
| `LAUNCH_ARGS` | `torch.distributed.run` launch arguments: number of nodes, processes per node, ports, etc. |
| `ENV_VARS` | Environment variables passed to the training subprocess |
| `UPDATE_GOLDEN` | Whether to update the golden baseline with the results of this successful run |

### suites.py

`suites.py` maintains the `TestCase` / `TestSuite` definitions and the suite registry: all test cases are collected in the `TestCaseCatalog` class, and each test suite combines the cases it needs in an uppercase list and registers it with `register_suite(...)`:

```python
class TestCaseCatalog:
    """Catalog of integration test cases."""

    BAILING_V3_SFT_16NPU = TestCase(
        path="bailing_v3/sft_16npu",
        framework="swift",
        mode="train",
        test_type="frozen-start",
        platform="npu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
            grad_norm=MetricTolerance(atol=1.0e-5, rtol=0.1),
        ),
    )

    QWEN3_5_MOE_SFT_2NPU = TestCase(
        path="qwen3_5_moe/sft_2npu",
        framework="llamafactory",
        mode="train",
        test_type="regular",
        platform="npu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
            grad_norm=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
        ),
    )


DEFAULT_SUITE: list[TestCase] = [
    TestCaseCatalog.BAILING_V3_SFT_16NPU,
    TestCaseCatalog.QWEN3_5_MOE_SFT_2NPU,
]

register_suite(
    TestSuite(
        name="default_suite",
        cases=DEFAULT_SUITE,
    )
)
```

`TestSuite` fields:

| Field | Description |
| --- | --- |
| `name` | Unique suite name, used by the command-line `--suite` option |
| `cases` | List of `TestCase` objects in the suite |

`TestCase` fields:

| Field | Description |
| --- | --- |
| `path` | Case directory relative to `cases/` (e.g. `qwen3_5_moe/sft_2npu`); also used as the log identifier and the output directory name |
| `framework` | Training framework (`swift` or `llamafactory`) |
| `mode` | Execution mode (`train` is currently supported) |
| `test_type` | Test type (e.g. `regular`, `frozen-start`; see the next section) |
| `platform` | Target platform (`cpu` or `npu`) |
| `compare` | Whether to compare against the golden baseline |
| `metrics` | Metric comparison configuration (`Metrics` + `MetricTolerance(atol, rtol)`) |

To add a new case, create its directory and `config.yaml` under `cases/`, add a `TestCase` definition to `TestCaseCatalog` in `suites.py`, then add it to the target suite list and register the suite.

### The Three Existing Cases

| Case (`TestCaseCatalog`) | Directory (`cases/<path>`) | Initial model and data | Training setup |
| --- | --- | --- | --- |
| `QWEN3_5_MOE_SFT_2CPU` | `qwen3_5_moe/sft_2cpu` | Self-built small Qwen model; small dataset bundled in `assets` | Swift, 2 CPU ranks, fp32, 10 steps |
| `QWEN3_5_MOE_SFT_2NPU` | `qwen3_5_moe/sft_2npu` | Self-built small Qwen model; small dataset bundled in `assets` | LLaMA-Factory, 2 NPUs, bf16, 10 steps |
| `BAILING_V3_SFT_16NPU` | `bailing_v3/sft_16npu` | Real Bailing tiny model; real science dataset | Swift, single node with 16 NPUs, bf16, 10 steps |

## Test Modes

`test_type` distinguishes the test method (see the functional tests feature in Megatron-LM for reference):

| Type | What is verified |
| --- | --- |
| `regular` | Regular SFT training compared against golden values; when no model path is specified, a random small model is generated on CPU automatically |
| `frozen-start` | Must start a new training run from the weights of a specified existing checkpoint and compare against golden values |
| `ckpt-resume` | Save a checkpoint mid-training and resume from it; verify that it matches the second half of continuous training |
| `frozen-resume` | Resume from a fixed historical checkpoint to check cross-version resume compatibility |
| `checkpoint-consistency` | Compare the numerical consistency of checkpoints saved under different parallel layouts or save formats |
| `release` | Run more steps to check convergence trends and long-term stability |

**Currently only `regular` and `frozen-start` are supported.** The other modes will be added later.

## Running Tests

All commands below are run from the **TorchTurbo repository root** (no extra `.sh` wrapper script or manual `PYTHONPATH` setup is needed). A test suite (`--suite`) is always the entry point:

| Argument | Description |
| --- | --- |
| `--suite` | Required. Name of a suite registered in `suites.py` (e.g. `default_suite`). |
| `--platform` | Optional. Target platform (`cpu` or `npu`); only runs the cases in the suite that match this platform. Omit to run every case in the suite. |

### CPU

Prepare the CPU runtime environment yourself:

```bash
python tests/integration_tests/run_test.py --suite default_suite --platform cpu
```

### NPU

`IntegrationTestWorkflow` automatically calls `scripts/runs/<model>/install_*_deps.sh` in the repository to install framework dependencies.

The `bailing_v3/sft_16npu` case requires you to prepare the model and data yourself; `/models/Ling-3.0-tiny` and `/datasets/AM-Thinking-v1-Distilled/science.jsonl` in `config.yaml` are example paths. After changing the weights or data, regenerate and confirm the golden values.

```bash
python tests/integration_tests/run_test.py --suite default_suite --platform npu
```

When the numerical regression check passes, it prints `Regression passed`.

## Current Development Status

### CPU Support and Initialization Consistency

This branch makes the following source changes to support CPU execution and deterministic weight initialization:

- CPU uses eager attention; NPU / CUDA keeps the FlashAttention path.
- Provides pure-PyTorch CPU reference implementations for `causal_conv1d` and `gated_delta_rule`.
- Explicitly initializes Bailing KDA's `dt_bias` to zero, so uninitialized parameters cannot cause inconsistent weights during small-model generation.

### Mode Support and Future Extensions

Numerical regression for SFT with both random small models and specified models is currently working. The following can be added later as needed:

- `ckpt-resume` / `frozen-resume`: verify recovery of the model, optimizer, scheduler, and training step count.
- `checkpoint-consistency`: verify state consistency across different parallel scales or save formats.
- Other test capabilities as needed.
