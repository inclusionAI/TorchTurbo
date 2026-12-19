# GLM-5.3-Flash NPU

See the [NPU Training Guide](../README_NPU.md) for dataset preparation,
container setup, and common training options.

## Model Preparation

Mount a GLM-5.3-Flash BF16 checkpoint in the container. Keep `config.json`
with `model_type` set to `glm5_next`, the tokenizer and processor files,
`model.safetensors.index.json`, and all indexed shards together. The
examples use an eight-layer checkpoint.

```bash
export MODEL=/models/GLM-5.3-Flash-8
```

Convert block-FP8 weights to BF16 before training. TorchTurbo builds only
the main decoder layers and sets `text_config.num_nextn_predict_layers`
to zero in memory. Leave the source checkpoint unchanged.

## Training Examples

Use separate environments for [ms-swift 4.6.1](https://github.com/modelscope/ms-swift/tree/v4.6.1)
and [LLaMA-Factory 0.9.5](https://github.com/hiyouga/LlamaFactory/tree/v0.9.5).
Both launchers add the framework source tree and TorchTurbo's `src`
directory to `PYTHONPATH`. Run the examples from the TorchTurbo repository
root inside the container.

The eight-layer ms-swift run used Python 3.11.15 on AArch64, PyTorch
2.10.0, `torch_npu==2.10.0.post4`, CANN 9.1.0, Triton 3.7.1,
`triton-ascend==3.2.2`, and `flash-linear-attention==0.6.0+main.954438d1`.

Start with the LLaMA-Factory dependencies in both environments.

```bash
pip install transformers==5.5.4 deepspeed==0.16.0 psutil==7.2.2 \
    peft==0.18.1 torchvision==0.25.0 torchaudio==2.10.0 \
    datasets==4.0.0 accelerate==1.11.0 trl==0.24.0
pip install tensorboard omegaconf pyparsing cycler kiwisolver matplotlib
```

For ms-swift only, apply these overrides last. The example runs
ms-swift 4.6.1 from source with `datasets==5.0.1`.

```bash
pip install binpacking==1.5.2 && \
    pip install datasets==5.0.1 && \
    pip install transformers==5.9.0
```

On each host, source CANN and check NPU availability and the sparse
attention operators. Set `ASCEND_TOOLKIT_ENV` if CANN is installed elsewhere.

```bash
source "${ASCEND_TOOLKIT_ENV:-/usr/local/Ascend/cann/set_env.sh}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import acl
import torch
import torch_npu

assert torch.npu.is_available()
assert callable(torch_npu.npu_sparse_flash_attention)
assert callable(torch.ops.npu.npu_sparse_flash_attention_grad)
PY
```

For fused mHC, also check that the vendor package exposes both the
forward and backward operators. In auto mode, TorchTurbo uses the
reference implementation if either operator is unavailable.

```bash
python - <<'PY'
import torch_npu
import cann_ops_transformer as ops

assert callable(ops.mhc_pre_sinkhorn_premix)
assert callable(ops.mhc_pre_sinkhorn_premix_backward)
PY
```

### Shared settings

For the eight-layer checkpoint, use one node with 16 NPUs and a
sequence length of 4,096.

```bash
export NNODES=1 NPUS_PER_NODE=16 SEQ_LEN=4096
export FINETUNING_TYPE=full
```

The [Swift YAML](../../../scripts/runs/glm5_next/swift_sft.yaml) and
[LLaMA-Factory YAML](../../../scripts/runs/glm5_next/lf_sft.yaml) both set
sequence parallelism (SP) to 2 and expert parallelism (EP) to 8. They
freeze the vision tower and multimodal projector and enable non-reentrant
activation checkpointing. Both launchers use BF16, a learning rate of
`1.25e-5`, and a default sequence length of 65,536. Set `TT_CONFIG` to
select a different YAML or pass `--tt_sp_size` and `--tt_ep_size` to
override its parallel settings.

Download [Science](../README_NPU.md#science) and mount the dataset under
`/datasets`. Choose a fresh `OUTPUT_DIR` outside the model directory for
each run. Reserve space for model and optimizer checkpoints and the
Hugging Face export.

### Text SFT with ms-swift

Set `SWIFT_SRC_DIR` to the checkout root containing `swift/`. Pass the
JSONL path directly. The `#4096` suffix selects 4,096 examples before
tokenization and length filtering.

```bash
export SWIFT_SRC_DIR=/workspace/bin/ms-swift
export DATASET="/datasets/AM-Thinking-v1-Distilled/science.jsonl#4096"
export OUTPUT_DIR=/output/glm5-next-swift
bash scripts/runs/glm5_next/swift_sft.sh \
    --tt_sp_size 2 --tt_ep_size 8 --max_steps 10 --tt_profiling false
```

The [Swift launcher](../../../scripts/runs/glm5_next/swift_sft.sh) calls
[run_swift.py](../../../scripts/runs/run_swift.py) with
`--model_type turbo_glm5_next`, the `glm5_next` template, and padding-free
packing. It uses `ignore_empty_think` for loss masking.

### Text SFT with LLaMA-Factory

Set `LLAMAFACTORY_SRC_DIR` to the directory containing the `llamafactory`
package. Register `science` in `DATASET_DIR/dataset_info.json`. For a local
copy, save the following file alongside `science.jsonl`.

```json
{
  "science": {
    "file_name": "science.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "conversations", "system": "system"},
    "tags": {
      "role_tag": "from",
      "content_tag": "value",
      "user_tag": "human",
      "assistant_tag": "assistant"
    }
  }
}
```

```bash
export LLAMAFACTORY_SRC_DIR=/workspace/bin/LLaMA-Factory/src
export DATASET_DIR=/datasets/AM-Thinking-v1-Distilled
export DATASET=science OUTPUT_DIR=/output/glm5-next-lf
bash scripts/runs/glm5_next/lf_sft.sh --max_samples 4096 --max_steps 10
```

The [LLaMA-Factory launcher](../../../scripts/runs/glm5_next/lf_sft.sh)
calls [run_lf.py](../../../scripts/runs/run_lf.py) with `--neat_packing`
and the `glm5_next` text template. For image or video datasets, set
`TEMPLATE=glm5_next_vl` in LLaMA-Factory. Swift uses `glm5_next` for both
text and multimodal inputs.

### Checkpoint and resume

Both launchers write `rank<node>-<timestamp>.log` under `OUTPUT_DIR`.
They set `--save_steps 200000000` and retain one checkpoint. Pass a
smaller `--save_steps` for periodic saves. Swift writes the final HF
export to `checkpoint-<step>/huggingface/` and LLaMA-Factory writes it to
`OUTPUT_DIR/huggingface/`.

To resume, keep `MODEL` pointing to the original checkpoint. Run the same
launcher with `--resume_from_checkpoint` pointing to a complete
[training checkpoint](../../../README.md#checkpoints), including optimizer
and scheduler state. Set `--max_steps` to the total target. For example,
to continue the eight-layer Swift run for ten more steps, keep its
single-node settings and dataset selection.

```bash
export DATASET="/datasets/AM-Thinking-v1-Distilled/science.jsonl#4096"
export OUTPUT_DIR=/output/glm5-next-swift
bash scripts/runs/glm5_next/swift_sft.sh \
    --resume_from_checkpoint "$OUTPUT_DIR/checkpoint-10" --max_steps 20
```

### Multi-node SFT

For the full checkpoint at 64K, the 12-node example uses 16 NPUs per
node, SP16, and EP32. Set `RANK` to the **node index** from 0 to 11 on
each host. Both launchers derive `NODE_RANK` from `RANK`. Set `MASTER_ADDR`
to the address of node zero and use the same port, model, dataset, and
shared output directory on every host. Run this in the ms-swift
environment on each node.

```bash
export SWIFT_SRC_DIR=/workspace/bin/ms-swift
export MODEL=/models/GLM-5.3-Flash
export NNODES=12 NPUS_PER_NODE=16 SEQ_LEN=65536
export RANK="${RANK:?Set the node index}"
export MASTER_ADDR="${MASTER_ADDR:?Set the address of node zero}"
export MASTER_PORT=23556
export DATASET=/datasets/AM-Thinking-v1-Distilled/science.jsonl
export OUTPUT_DIR=/output/glm5-next-swift-64k
bash scripts/runs/glm5_next/swift_sft.sh --tt_sp_size 16 --tt_ep_size 32
```

### NPU operator selection

- **KDA and causal convolution.** In auto mode, TorchTurbo selects
  AscendC for supported inputs when the corresponding `fla_npu` kernels
  are available. With only Flash Linear Attention installed, look for
  `fla_kda` and `fla_causal_conv1d` in the operator table. The number of
  KDA heads must be divisible by the SP size.
- **mHC.** Look for `GLM-5.3-Flash using fused NPU mhc_pre_sinkhorn_premix`.
  Under auto selection, `mHC pre fallback` reports why the reference
  implementation ran instead. The fused training path requires four
  streams, a hidden dimension divisible by 128, and 20 Sinkhorn iterations.
- **Sparse attention.** The NPU path uses a frozen k-pool indexer and
  requires both `torch_npu.npu_sparse_flash_attention` and
  `torch.ops.npu.npu_sparse_flash_attention_grad`.

## Validation scope

The eight-layer ms-swift example completed ten steps on 16 NPUs with
SP2, EP8, and a sequence length of 4,096. It used FLA for KDA and causal
convolution and fused NPU mHC premix. The run saved the native checkpoint
and HF export. This check covered text SFT only. It did not exercise
AscendC KDA, multimodal training, or checkpoint resume.

## Implementation map

Paths are relative to the [model directory](../../../src/torchturbo/models/glm5_next).

| Responsibility | Entry points |
| --- | --- |
| Model registration, weight conversion, and MTP handling | `model.py`, `configuration_glm5_next.py` |
| Text and vision towers, packed sequences, and loss masking | `modeling_glm5_next.py` |
| FSDP2 placement, expert parallelism, and activation checkpointing | `parallel_plan.py` |
| KDA, sparse attention, RMSNorm, and mHC | `npu.py` |
| Processor compatibility and LLaMA-Factory templates | `processing_glm5_next.py`, `lf_template.py` |
| Swift registration and SFT launchers | [Swift model registry](../../../src/torchturbo/adapters/msswift/model_registry.py), [training scripts](../../../scripts/runs/glm5_next) |
| Text and vision FLOP estimates | `mfu.py` |
