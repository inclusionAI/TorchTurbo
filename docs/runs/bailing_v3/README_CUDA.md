# Ling-3.0-tiny CUDA full SFT

This recipe uses the existing ms-swift entry point and Bailing Hybrid
implementation for single-node BF16 full SFT. The comparison starts at
`0bb8e8608ce85803ce49ff7f7428860adb582041` for [Issue #89][issue].
The primary sequence length is 2048. The secondary configuration uses 4096.

## Inputs and environment

The training source is pinned to the commit above. The baseline launcher,
engine YAML and measurement callback are archived at `f299c35`. The paired
driver, regression tests, head probe and resume checks are at `7186f32`.
These commits package the experiments. Both arms use the same model code.
For the memory comparison only `LOSS_CHUNK_SIZE` changes from 1024 to 512.
Use the later revision to reproduce both arms.

The current branch also includes upstream's [tiny CUDA recipe](README_GPU.md).
Use that recipe for the standard GPU setup and this one for the CPU-offload
experiments. The current head probe passes `detach_weights=[False]` for
the trainable language-model head. Use the matching probe from each
historical checkout when reproducing the measurements on its pinned engine.

The reference system ran Linux and Python 3.11.5 with two RTX 4090 cards (24,564 MiB each,
PCIe NODE, driver 550.144.03), CUDA 12.8 PyTorch 2.10.0, Triton 3.6.0,
FlashAttention 2.8.3.post2, FLA 0.5.2, Transformers 5.9.0, ms-swift 4.4.2
and datasets 4.8.4. The workers limited their CUDA allocator to 48% of
each card. Both arms used full FSDP2 CPU offload and disabled NCCL P2P.
These numbers describe this host, including its CPU optimizer and PCIe
costs. Reserve both GPUs, sufficient host RAM and checkpoint space first.
Other GPUs on the server can run unrelated jobs. Per-process GPU samples
were used to reject runs with competing compute during measurement.

Start in a clean Linux Python environment with matching CUDA build tools.
Use the [Swift dependencies][swift-deps] for platform-specific prerequisites.
Install a matching FlashAttention wheel or build against that PyTorch.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . ms-swift==4.4.2 transformers==5.9.0 datasets==4.8.4 flash-linear-attention==0.5.2
python -m pip install flash-attn==2.8.3.post2 --no-build-isolation
python -m pip check
```

Use the same local revisions for all experiments.

- ModelScope model `inclusionAI/Ling-3.0-tiny` at revision
  `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`. Verify the BF16 shards using the
  published snapshot checksums.
- Hugging Face dataset `a-m-team/AM-Thinking-v1-Distilled` at revision
  `186b575b5cc2113f8ba81d4f4ac9ae2494633829`, file `science.jsonl`.
  SHA-256 is `777d4d69f3a7aec7a255857f07403565a0c6defbfd473d17b205cbd0730b6bb0`.

Set `MODEL` to the local snapshot destination and `DATASET_ROOT` to the
local dataset directory before downloading.

```bash
modelscope download --model inclusionAI/Ling-3.0-tiny \
  --revision 0a9ee734a409577fa0cff0ff48b48df008e7d8d4 --local_dir "$MODEL"
hf download a-m-team/AM-Thinking-v1-Distilled data/science.jsonl --repo-type dataset \
  --revision 186b575b5cc2113f8ba81d4f4ac9ae2494633829 \
  --local-dir "$DATASET_ROOT"
export DATASET="$DATASET_ROOT/data/science.jsonl"
echo "777d4d69f3a7aec7a255857f07403565a0c6defbfd473d17b205cbd0730b6bb0  $DATASET" | sha256sum -c
```

## Launch and resume

Run from the repository root. Create a full-offload config for the
reference GPUs. The [online estimator][mfu-table] lacks an RTX 4090 entry.
Set the card explicitly and disable online reporting. Offline estimation
below uses 165.2 dense BF16 TFLOP/s per GPU.

```bash
export MFU_CARD=rtx4090 PEAK_BF16_TFLOPS=165.2 NPROC_PER_NODE=2 SEQ_LEN=2048
export DATASET_NUM_PROC=1 DATALOADER_NUM_WORKERS=0 NCCL_P2P_DISABLE=1 GRAD_ACCUM=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TT_CONFIG="$PWD/tiny-offload.yaml"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import os
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path("scripts/runs/bailing_v3/sft_cuda.yaml").read_text())
engine = cfg["engine_config"]
engine["backend_config"] = {"cpu_offload": {"enabled": True, "mode": "full"}}
engine["mfu"] = {"enabled": False, "card": "rtx4090"}
with open(os.environ["TT_CONFIG"], "x") as output:
    yaml.safe_dump(cfg, output)
PY
python -c '
import sys
from swift.pipelines.export.cached_dataset import export_cached_dataset
import torchturbo
torchturbo.activate("msswift")
export_cached_dataset(sys.argv[1:])
' --to_cached_dataset true --template_mode train --model "$MODEL" \
  --model_type turbo_bailing_hybrid --template ling_v3 \
  --add_non_thinking_prefix true --loss_scale ignore_empty_think \
  --dataset "$DATASET" --dataset_num_proc 4 --dataset_shuffle true \
  --data_seed 71 --seed 71 --max_length 4096 --output_dir "$PWD/science-cache"
export CACHED_DATASET="$PWD/science-cache/train"
```

Set `RESULTS` to an absolute directory on a volume with room for a full
checkpoint (about 88.23 GiB), caches and temporary writes. Use a new
directory for each configuration. The callback stops the 110-step
schedule after saving at step 100. The second process requires both AdamW
moments and step 100 in the Trainer and scheduler before resuming.

```bash
export LOSS_CHUNK_SIZE=1024  # Repeat with 512 and a fresh RESULTS path
export MAX_STEPS=110 SAVE_STEPS=100
export OUTPUT_DIR="$RESULTS/initial"
launcher=scripts/runs/bailing_v3/swift_sft_cuda.sh
plugin="$PWD/scripts/runs/bailing_v3/verify_cuda_resume.py"
unset RESUME_FROM_CHECKPOINT
bash "$launcher" --dry-run
bash "$launcher" --add_version false --external_plugins "$plugin" --callbacks stop_after_native_checkpoint
export RESUME_FROM_CHECKPOINT="$OUTPUT_DIR/checkpoint-100"
export OUTPUT_DIR="$RESULTS/resumed"
bash "$launcher" --add_version false --save_strategy no --external_plugins "$plugin" --callbacks verify_resumed_state
unset RESUME_FROM_CHECKPOINT
```

Verify steps 1 through 100 and 101 through 110 in the two logging.jsonl
files. Check finite loss, gradient norm and learning rate at each step.
The effective global batch is two packed examples (one per DP rank,
one accumulation step). Activation checkpointing stays enabled.

### Collecting a stable timing and memory window

Use a fresh output path for each configuration and repeat. The callback
supports data parallel runs with `sp_size=1` and `ep_size=1`. The launcher
settings for model, data, hardware, and the measured configuration must be
identical within a comparison.

To reuse preprocessing, export a cache with ms-swift's
`--to_cached_dataset true` using the pinned model and data, the same training
template options, seed 71, and maximum length 4096. Set `CACHED_DATASET` to the
export's `train` directory. Swift filters the saved lengths to the selected
`SEQ_LEN` before packing. Both arms of a comparison must use the same cache.
When `CACHED_DATASET` is unset, the launcher reads the raw `DATASET`.

On a reserved GPU pair, use a fresh results directory for each comparison.
Set `TT_CONFIG` to the full offload YAML above for the two-card RTX 4090 setup.
The driver runs three pairs in alternating order. Each run starts a new
Trainer and records 50 steps after 20 warmup steps. Use an absolute output path.

```bash
export MFU_CARD=rtx4090 PEAK_BF16_TFLOPS=165.2 NPROC_PER_NODE=2
export DATASET_NUM_PROC=1 DATALOADER_NUM_WORKERS=0 NCCL_P2P_DISABLE=1
export GRAD_ACCUM=1
SEQ_LEN=2048 RESULTS="$PWD/chunks-2048" bash scripts/runs/bailing_v3/benchmark_cuda.sh chunk
SEQ_LEN=4096 RESULTS="$PWD/chunks-4096" bash scripts/runs/bailing_v3/benchmark_cuda.sh chunk
SEQ_LEN=2048 RESULTS="$PWD/chunks-2048-four" bash scripts/runs/bailing_v3/benchmark_cuda.sh chunk4
SEQ_LEN=2048 RESULTS="$PWD/threads-2048" bash scripts/runs/bailing_v3/benchmark_cuda.sh threads
```

The `chunk` comparison uses one OpenMP and MKL thread per rank for both
arms. Use `chunk4` for four threads on both arms. The thread ablation holds the chunk at 512 and changes both thread
counts from one to four. Evaluate this ablation using throughput and MFU.
The combined memory and throughput flag applies to the primary chunk comparison.
To run a single measurement manually, use the following commands.

```bash
export TORCHTURBO_BENCHMARK_WARMUP=20
export TORCHTURBO_BENCHMARK_STEPS=50
export TORCHTURBO_BENCHMARK_DIR="$OUTPUT_DIR/ranks"
export MAX_STEPS=70
metrics="$PWD/scripts/runs/bailing_v3/benchmark_cuda_metrics.py"
bash scripts/runs/bailing_v3/swift_sft_cuda.sh \
  --add_version false --save_strategy no --tt_log_mfu false \
  --external_plugins "$metrics" --callbacks torchturbo_cuda_benchmark
python "$metrics" "$TORCHTURBO_BENCHMARK_DIR" --world-size "$NPROC_PER_NODE"
```

The callback reads packed segment lengths before device transfer, resets
memory peaks after warmup, and synchronizes CUDA at each measured step
boundary. The summary uses the slowest rank per step and counts the packed
tokens once across data-parallel ranks. The per-rank files retain segment
lengths for offline FLOP estimates. They also hash the inputs, labels,
loss weights, and boundaries across the warmup and measured steps to
check that each repetition uses identical inputs in the same rank order.

Once both arms have at least three repetitions at the same sequence length,
compare their medians using the corresponding rank directories.

```bash
python "$metrics" --world-size "$NPROC_PER_NODE" \
  --baseline baseline-*/ranks --candidate candidate-*/ranks
```

The comparison reports allocated and reserved peaks, throughput, and step
time. It checks the 10% allocated-memory reduction and 5% throughput-loss
thresholds. Run the correctness and profiler checks separately.

Add the model config, the engine config used by both arms, and the GPU's
dense BF16 Tensor Core peak to estimate MFU and HFU from the same window.
Use the TorchTurbo environment for this calculation.

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  python "$metrics" --world-size "$NPROC_PER_NODE" \
  --baseline baseline-*/ranks --candidate candidate-*/ranks \
  --model-config "$MODEL/config.json" \
  --engine-config "$TT_CONFIG" --peak-bf16-tflops 165.2
```

The example uses the RTX 4090 dense BF16 peak with FP32 accumulation.
The Bailing Hybrid recipe uses the actual packed segments, 24 layers,
MLA/KDA attention, eight active routed experts out of 128 and one shared
expert in MoE layers. MTP is disabled in the model and engine. DP sums
rank-local packed work once, with EP and SP both one. MFU estimates forward and backward as three forward passes.
With activation checkpointing, HFU adds one forward pass as an approximation
of recomputation. These estimates use the synchronized measurement window
and do not measure kernel-level FLOPs. [NVIDIA Ada specifications, table 2][ada]

### Recommendation and final comparison

On the offloaded dual RTX 4090 host, use four CPU threads per rank.
Use 512-token chunks for lower training memory or 1024 when prioritizing
throughput. These results use the same two packed examples per optimizer
step at length 2048. The baseline and final combination use the same
training source and entry point. The thread controls are explicit in
`benchmark_cuda.sh` at `7186f32`.

| Configuration | GPU | Length / batch | Peak allocated / reserved GiB | Median step s | Effective tokens/s | MFU / HFU | Max relative logged loss difference |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| 1024, 1 thread, f299c35 | 2 x 4090 | 2048 / 2 | 3.342 / 7.744 | 26.64 | 144.20 | 0.313% / 0.418% | Reference |
| 512, 1 thread, 7186f32 | 2 x 4090 | 2048 / 2 | 2.877 / 7.297 | 23.49 | 163.74 | 0.356% / 0.474% | 0.738% |
| 1024, 4 threads, 7186f32 | 2 x 4090 | 2048 / 2 | 3.342 / 7.744 | 12.79 | 301.81 | 0.656% / 0.874% | Four-thread reference |
| 512, 4 threads, 7186f32 | 2 x 4090 | 2048 / 2 | 2.877 / 7.297 | 13.08 | 293.76 | 0.638% / 0.851% | 0.692% vs four-thread reference |

With both arms at four threads, the 512 chunk cut peak allocation by
13.92% and cost 2.67% throughput. This passes the primary 10% reduction
and 5% slowdown limits. MFU changed by -0.0175 percentage points. The
1024 repeats measured 301.75, 302.35 and 301.81 tokens/s. The 512 repeats
measured 272.33, 294.50 and 293.76. The latter runs came from the thread
ablation, followed by the three 1024 controls. The groups ran at different
times, so CPU load and scheduling can influence the difference. The driver
interleaves arms for new runs. Avoid attributing the CPU speedup to chunking.

The maximum logged loss difference across the nine pairings of the initial
baseline and final combination was 0.665%. All 21 included 70-step runs
had finite logged losses and gradient norms, matching per-step learning
rates and identical per-rank input digests within each sequence length.
At 4096 the maximum relative loss difference between chunks was 0.371%.
The fixed-weight CUDA head probe uses the full vocabulary and masked,
fractionally weighted synthetic labels. With 1024 as reference, the
512 chunk produced these relative errors (denominator offset 1e-8).

| Length | Loss | Hidden gradient L2 | Output weight gradient L2 |
| ---: | ---: | ---: | ---: |
| 2048 | 0 | 0.005584 | 0.00002593 |
| 4096 | 7.79e-8 | 0.005530 | 0.00003100 |

Per-rank medians in GiB for the stable measurement window follow. The
tables above take the rank maximum within each run before the median.

| Length / chunk | Rank 0 allocated / reserved | Rank 1 allocated / reserved |
| --- | --- | --- |
| 2048 / 1024, both thread settings | 3.3417 / 7.588 | 3.3422 / 7.744 |
| 2048 / 512, both thread settings | 2.8764 / 7.141 | 2.8768 / 7.297 |
| 4096 / 1024 | 3.5117 / 8.152 | 3.5122 / 8.150 |
| 4096 / 512 | 3.2163 / 7.553 | 3.2148 / 7.553 |

Run the offline reducer tests and model contract checks from the repository root.

```bash
python -m pytest -q tests/unit_tests/scripts/test_bailing_cuda.py \
  tests/unit_tests/models/bailing_hybrid/test_chunked_loss_contract.py \
  tests/unit_tests/ops/test_cuda_token_ce.py
```

### Measured results at sequence length 2048

Both configurations ran on the same two RTX 4090 GPUs with FSDP2 full CPU
offload, BF16, activation checkpointing, FlashAttention, and the same cached
packed examples. Use `MFU_CARD=rtx4090`, `NCCL_P2P_DISABLE=1`,
`DATASET_NUM_PROC=1`, and `DATALOADER_NUM_WORKERS=0` to reproduce this host's
setup. The engine settings are shown in the launch section.

Set `LOSS_CHUNK_SIZE` to 1024 or 512 and use the stable timing procedure above.
The table reports the median of three independent runs per configuration.
One 512-token run with observed activity from another GPU process was rerun
and excluded. The six included runs used identical inputs on each rank.

| Loss chunk size | Peak allocated | Peak reserved | Effective tokens/s | Median step time | Estimated MFU | Estimated HFU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 3.342 GiB | 7.744 GiB | 144.20 | 26.64 s | 0.313% | 0.418% |
| 512 | 2.877 GiB | 7.297 GiB | 163.74 | 23.49 s | 0.356% | 0.474% |

The 512-token setting reduced peak allocated memory by 13.92% and increased
throughput by 13.55% in the designated 2048-token primary configuration with
full CPU offload. This meets the primary configuration's memory and throughput
targets.

At the start of training, both settings had a peak allocation of 6.656 GiB
per rank. Peak reserved memory was 7.920 GiB on rank 0 and 7.900 GiB on rank 1.
These counters were sampled before the benchmark warmup reset. The stable
measurements above excluded checkpoint saves.

All six runs completed 70 steps with the same learning rate at each step.
Their logged losses and gradient norms were finite. Comparing the logged loss
at each step across all nine baseline/candidate run pairs gave a median relative
difference of 0.128% and a maximum of 0.738%. These values describe the observed
training trajectories. Fixed-input loss and gradient parity are checked separately.

### Measured results at sequence length 4096

The secondary configuration used the same GPU pair and training settings,
with the same input cache packed to 4096 tokens. Each arm has three valid
runs with 20 warmup steps and 50 measured steps per run. The replacement for
the third 512 run passed the GPU activity check with 89 samples in its
measurement window.

| Loss chunk size | Peak allocated | Peak reserved | Effective tokens/s | Median step time | Estimated MFU | Estimated HFU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 3.512 GiB | 8.152 GiB | 326.11 | 24.40 s | 0.720% | 0.960% |
| 512 | 3.216 GiB | 7.553 GiB | 325.07 | 24.53 s | 0.718% | 0.957% |

Peak allocated memory fell by 8.43%. Reaching a 10% reduction at this length
would require another 56.6 MiB. Throughput fell by 0.32%, within the 5% limit
used for the primary configuration. The individual runs ranged from 306.48
to 326.23 tokens/s for 1024 and from 306.38 to 328.96 tokens/s for 512. Given
this spread, the median difference does not isolate the cost of chunk size.
Both settings had the same 6.656 GiB initialization allocation peak per rank.

Smaller chunks reduce the size of the temporary logits and cross-entropy
buffers. The FP32 output weight-gradient accumulator and the input-gradient
buffer are allocated independently of chunk size. Other training allocations
can also determine the overall peak. A whole-step memory snapshot is needed
to identify which allocations overlap at the 4096-token peak.

The isolated 4096-token output-head probe measured 4.08 GiB at chunk size
1024 and 2.73 GiB at 512, with median runtimes of 106.71 and 102.81 ms. It
used real output-head weights and synthetic hidden states. These figures
explain why chunking remains useful for the head itself, while the full
Trainer measurement is needed to quantify the end-to-end gain.

### Additional 4096 experiment with pageable CPU offload

This comparison changes both prefetch and chunk size. Compare only
within this table. Both arms used the same two RTX 4090s across NUMA
nodes, four OMP/MKL threads per rank, NCCL P2P disabled, and a per-rank
CUDA allocator limit of 0.48 of device memory. After pinned allocation
errors, both arms used an isolated copy with FSDP2
`CPUOffloadPolicy(pin_memory=False)`. The YAML switch below exposes
that setting for full offload. It defaults to true. Neither arm used
the experimental token CE override.

| Prefetch / chunk | Peak allocated / reserved (GiB) | Median step (s) | Effective tokens/s | Est. MFU / HFU |
| --- | ---: | ---: | ---: | ---: |
| auto / 1024 | 3.512 / 8.152 | 50.86 | 155.59 | 0.344% / 0.458% |
| native / 256 | 2.652 / 6.842 | 43.26 | 183.18 | 0.405% / 0.539% |

The median steady-state allocated peak fell 24.47%. The throughput
median rose 17.73%, but the [six run records](4096-pageable.csv)
show substantial host variability. Each run processed 398,539 measured
tokens over steps 21–70 with matching per-rank input digests. These
peaks exclude initialization and checkpoint saves. A short screen
(two warmup and four measured steps) gave 3.215 GiB for auto / 256
and 3.512 GiB for native / 1024. Neither change alone reproduced the
combined reduction in that screen.

Start with the full-offload YAML above. Set
`engine_config.backend_config.cpu_offload.pin_memory: false` in both
copies. Add `prefetch_strategy: native` alongside `cpu_offload` in
the second copy only. To match the allocator cap, call
`torch.cuda.set_per_process_memory_fraction(0.48, local_rank)` in
each worker before model initialization.

```bash
export SEQ_LEN=4096 TT_CONFIG="$PWD/pageable.yaml" NATIVE_CONFIG="$PWD/pageable-native.yaml"
RESULTS="$PWD/pageable-4096" bash scripts/runs/bailing_v3/benchmark_cuda.sh native256
probe=scripts/runs/bailing_v3/bench_flash_weighted_head.py
python "$probe" --model "$MODEL" --candidate-chunk 256 --unweighted
python "$probe" --model "$MODEL" --candidate-chunk 256
```

With fixed real head weights and synthetic masked BF16 inputs at
2048 and 4096, comparing 256 against 1024 with and without token
weights gave maximum relative loss error 2.17e-7, hidden gradient
relative L2 0.00732 and head gradient relative L2 0.0000444.
This checks the loss and output projection only.

For recovery, repeat the two launch commands under "Launch and resume"
with a fresh results directory, `TT_CONFIG="$NATIVE_CONFIG"`,
`SEQ_LEN=4096`, `LOSS_CHUNK_SIZE=256` and four OMP/MKL threads per rank.
The 110-step schedule stopped after saving a 94,739,357,696-byte
native checkpoint at step 100 on a temporary RAM filesystem. On restart
both ranks reported Trainer and scheduler step 100 and nonempty AdamW
first and second moments (15,786,779,712 FP32 elements combined per rank).
Steps 1–100 and 101–110 were contiguous with finite loss, gradient norm
and learning rate. Selected entries from the Trainer logs follow.

| Step | Loss | Gradient norm | Learning rate |
| ---: | ---: | ---: | ---: |
| 100 | 0.49147713 | 1.40150607 | 3.2e-7 |
| 101 | 0.52834445 | 1.49593675 | 2.8e-7 |
| 110 | 0.54356170 | 1.39895785 | 1.0e-7 |

An earlier attempt ran out of device memory during the first resumed
backward pass when a separate process occupied the GPU. The complete
rerun passed on its first restart. NCCL warned about process-group
cleanup on exit. This tests recovery and finite updates, without a
bitwise comparison to uninterrupted training.

### CPU affinity control at sequence length 4096

The [six runs](4096-numa.csv) used native prefetch and chunk 256 in
both arms, with the same pageable offload, two GPUs on separate NUMA
nodes, four OMP/MKL threads per rank, P2P disabled and 0.48 allocator
limit as above. Only CPU affinity changed. Order was ABBAAB, with
A = base (inherited) and B = opt (CPUs local to the rank's GPU).
Steps 21-70 processed 398,539 effective tokens per run. Per-rank input
digests and packed lengths matched. The current reducer reproduced the
rates from the saved rank records. The training runs used the original
experimental checkout and a fixed CPU list checked against each PCI node.

| Rank affinity | Effective tokens/s by run | Median | Median step (s) | Est. MFU |
| --- | --- | ---: | ---: | ---: |
| Inherited | 180.75, 188.84, 148.23 | 180.75 | 43.05 | 0.3992% |
| GPU-local | 192.72, 192.71, 197.36 | 192.72 | 41.26 | 0.4256% |

Median throughput increased 6.62% and estimated MFU rose 0.0264
percentage points on this host. Allocated peak fell only 0.0374%.
This comparison alone misses the memory target. Do not add these
changes to the prefetch/chunk comparison. The inherited runs varied
substantially. All 70 updates had finite loss and gradient norm, but
trajectories varied (maximum relative differences vs base1 across all
runs were 0.41% and 10.11% respectively, rounded up).

To reproduce the placement on Linux, save the following as an executable
`local-worker.py`. Set `CUDA_VISIBLE_DEVICES` to full GPU UUIDs in rank
order. Set `BASE_WORKER` to the same Python executable or allocator
wrapper in both arms. For the baseline set `PYTHON_EXEC="$BASE_WORKER"`.
For the local arm set `PYTHON_EXEC="$PWD/local-worker.py"` before launching
the same torchrun recipe. This helper reproduced both CPU masks and
argument forwarding in a dry run. It only narrows the inherited CPU set.
Check the node mapping before comparing results on another host.

```python
#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import sys

rank = int(os.environ["LOCAL_RANK"])
gpu = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank].strip()
if not gpu.startswith("GPU-"):
    raise SystemExit("Use full GPU UUIDs in CUDA_VISIBLE_DEVICES")
bus = subprocess.check_output(
    ["nvidia-smi", "-i", gpu, "--query-gpu=pci.bus_id", "--format=csv,noheader"],
    text=True,
).strip().lower()
domain, address = bus.split(":", 1)
pci = Path("/sys/bus/pci/devices") / f"{int(domain, 16):04x}:{address}"
node = int((pci / "numa_node").read_text())
if node < 0:
    raise SystemExit("Unknown GPU NUMA node")
local = {int(p.name[3:]) for p in Path(f"/sys/devices/system/node/node{node}").glob("cpu[0-9]*")}
allowed = local & os.sched_getaffinity(0)
if not allowed:
    raise SystemExit("No permitted CPUs on GPU node")
os.sched_setaffinity(0, allowed)
print(f"rank={rank} node={node} cpus={sorted(allowed)}", flush=True)
worker = os.environ["BASE_WORKER"]
os.execvp(worker, [worker, *sys.argv[1:]])
```

### Full checkpoint recovery at sequence length 2048

Both chunk settings saved full training state at optimizer step 100 and
resumed through step 110 in fresh processes with one and four threads per
rank. The four-thread reruns used the resume plugin in this PR. Each rank
reported 15,786,779,712 restored FP32 AdamW moment elements and the plugin
required the scheduler and Trainer to be at step 100. Loss, gradient norm
and learning rate were finite throughout. This checks state restoration and
continued updates without claiming bitwise equality to uninterrupted training.

| Threads / chunk | Loss at step 100 | Step 101 | Step 110 |
| --- | ---: | ---: | ---: |
| 1 / 1024 | 0.49937072 | 0.46214435 | 0.56244731 |
| 1 / 512 | 0.49823242 | 0.46173996 | 0.56105226 |
| 4 / 1024 | 0.49857217 | 0.46156555 | 0.56419647 |
| 4 / 512 | 0.49830413 | 0.46288946 | 0.56219745 |

Verified log excerpts common to both four-thread runs (one rank shown):

```text
TRAINING_STEPS_VERIFIED 1-100 count=100
RAM_CHECKPOINT_WRITTEN
RESUME_STATE_OK step=100 moments={'torch.float32': 15786779712}
TRAINING_STEPS_VERIFIED 101-110 count=10
RAM_CHECKPOINT_RESUME_FINISHED
```

The run wrapper checked the step ranges and used a private RAM filesystem.
The resume plugin emits the state and memory records. For four threads the
save window peaked at 17.3 / 16.7 MiB allocated on ranks 0 / 1 for both
chunks. Reserved memory was 7.588 / 7.744 GiB for 1024 and 7.141 / 7.297 GiB
for 512. These are CUDA allocator counters during the save callback, separate
from checkpoint storage and host RAM. The launcher logged a ProcessGroupNCCL
warning about missing explicit process-group destruction at exit. The workers
exited and all restart checks completed without a communication hang.

### Separating training traces and memory snapshots

Reuse the same model, cached input, GPUs, and offload settings. Use fresh output
directories for each command and repeat both commands for `LOSS_CHUNK_SIZE=512`.
The CUDA profiler skips one step, warms up for ten steps, and records one step.
The snapshot records allocation history through optimizer step 3, after AdamW
has initialized its state.

```bash
LOSS_CHUNK_SIZE=1024 MAX_STEPS=12 OUTPUT_DIR="$RESULTS/trace-1024" \
  bash scripts/runs/bailing_v3/swift_sft_cuda.sh \
  --add_version false --save_strategy no --tt_log_mfu false --tt_profiling true
LOSS_CHUNK_SIZE=1024 MAX_STEPS=4 OUTPUT_DIR="$RESULTS/snapshot-1024" \
  bash scripts/runs/bailing_v3/swift_sft_cuda.sh \
  --add_version false --save_strategy no --tt_log_mfu false --tt_memory_snapshot_steps 3
```

Check for each rank's trace under `profiling/` and snapshot under
`memory_snapshot/`. Inspect attention, grouped matrix multiplication, NCCL,
and host-device transfers in the trace. Use the union of intervals to compute
GPU busy time when streams overlap. Report host-device bytes and wall time
alongside the GPU durations. The CUDA allocator snapshot covers GPU tensors.
For CPU offload, record host memory separately during training, including both
Trainer ranks, and use the trace to quantify transfer costs.

### CPU offload diagnostics at sequence length 2048

Both chunks completed a 12-step trace run and a separate four-step snapshot
run, retaining the trace and the step-3 snapshot from each rank. The reserved
memory column reports the snapshot capture point. The stable benchmark
peaks are reported separately above.

| Chunk | Sampled process tree peak PSS | Per-rank HtoD / DtoH | Copy activity union per rank | Copy outside GPU kernel intervals | AdamW share of profiled step | Reserved at snapshot, rank 0 / 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 146.79 GiB | 58.42 / 42.34 GiB | 5.04–5.07 s | 4.10–4.16 s | 57.6–62.7% | 7.586 / 7.738 GiB |
| 512 | 147.13 GiB | 58.42 / 42.34 GiB | 4.64–4.66 s | 3.64–3.77 s | 61.5–67.3% | 7.139 / 7.291 GiB |

The copy counts describe all transfers in the captured activity. Matching
GPU copies to CPU operator external IDs attributed about 28.96 GiB HtoD to
FSDP all-gather and 14.70 GiB DtoH to FSDP post-backward reduction per rank.
Process tree PSS is the sampled footprint of the entire diagnostic job.
Copy activity outside GPU kernel intervals describes timeline overlap
and is not a direct measurement of critical-path delay.

Replaying the allocation history to the largest live set shows a change
in the peak location. For each rank, track allocations by address from
`alloc` until `free_requested` and group the live bytes at the peak by
the first Python frame. This counts allocations observed during recording.

| Chunk | Recorded live peak, rank 0 / 1 | Largest allocation sites at that peak on each rank |
| ---: | ---: | --- |
| 1024 | 3.3401 / 3.3400 GiB | FP32 weight gradient 921 MiB, FP32 logits 614 MiB, matmul operand conversion 614 MiB, linear output 307 MiB |
| 512 | 2.8743 / 2.8744 GiB | FSDP collective allocations 2345 MiB, autograd 256.5–256.6 MiB, model code 137.9–138.0 MiB |

For the 2048-token full offload setup, choose `LOSS_CHUNK_SIZE=512` to
reduce the output-head peak. The new peak occurs during FSDP collectives.
Further reductions to the chunk size alone may offer little additional
benefit. Investigate the lifetime of collective buffers before trading
more projection calls for smaller logits.

### CPU thread ablation

At chunk 512, changing OMP and MKL threads per rank from one to four
raised the three-run median from 167.77 to 293.76 effective tokens/s
(+75.09%). The corresponding median step times were 22.97 and 13.08 s.
Allocated and reserved peaks stayed at 2.877 and 7.297 GiB. Estimated MFU
rose from 0.364% to 0.638% (+0.274 percentage points), and HFU from 0.486%
to 0.851%. At fixed chunk size the joint memory flag is false as expected.
The one-thread control here was independently repeated. Keep both thread
counts configurable and check CPU contention before adopting four threads.

For additional attribution, the following ranges sum activity durations
over each trace file on each rank. They can include overlapping events.
They are not additive wall time fractions. Kernel names were classified
in order by NCCL, attention (flash forward/backward, FMHA, attn or KDA),
grouped GEMM, routing (topk, routing, route or permute), then GEMM.
The data column sums DataLoader next events.

| Chunk | NCCL ms | Attention ms | Routing ms | GEMM ms | Data ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 4075–6134 | 25.5–26.9 | 2.6–2.9 | 371–395 | 11.3–15.4 |
| 512 | 3014–3843 | 22.8–27.9 | 2.6–2.7 | 354–394 | 10.6–13.8 |

No kernel name uniquely identified grouped GEMM. Generic GEMMs include
other projections, and fused kernels may hide routing or attention.
Prioritize AdamW thread tuning on CPU-offloaded hosts. Next, investigate
overlap of all-gather copies with compute. Copy activity outside kernel
intervals accounts for roughly 14–16% of profiled step time, an upper
bound on the opportunity before dependencies and buffer costs.

### Output-head MFU experiments

For an experimental full SFT comparison, merge the following into the
existing engine configuration for the candidate only. Keep the baseline's
chunk size, CPU threads, offload, packing, and seed fixed to isolate CE.

With ms-swift's binary `ignore_empty_think` mask, the default template
can encode the mask in the labels and omit `loss_scale`. This selects
the existing sum reduction even when the override is registered. For
the weighted-path experiment, pass `--is_binary_loss_scale false` to
**both** launch commands on versions supporting that option. Verify
matching inputs and explicit token weights on each rank, then confirm
that the candidate executes the unreduced kernel during training.
Report this experiment separately from default-template comparisons.

```yaml
engine_config:
  ops:
    overrides:
      cross_entropy_loss: flash_attn_token_ce
```

This override uses FlashAttention for unreduced FP32 token losses with
integer class targets. The existing loss code still applies the token
weights and normalizer. Remove the override to restore auto dispatch.
The isolated results below do not establish an end-to-end speedup.

Run the isolated weighted-loss prototype in a fresh Python process with
one visible CUDA device and the same model snapshot.

```bash
probe=scripts/runs/bailing_v3/bench_flash_weighted_head.py
python "$probe" --model "$MODEL"
python "$probe" --model "$MODEL" --flash
```

In the isolated 2048-token, 512-chunk output-head trace, four FP32 `addmm_`
kernels used 18.29 ms out of 53.56 ms of CUDA kernel time. The native weight
gradient path casts each BF16 operand to FP32 to match its accumulator. An
independent experiment can test BF16 operands with FP32 accumulation and
check for an in-place update. Allocating a separate full-vocabulary FP32
product would add about 0.90 GiB of transient storage for Ling-3.0-tiny.
Compare loss, input and weight gradients, elapsed time, and peak allocation
before considering a change to the provider.

The weighted cross-entropy prototype targets the per-token reduction path.
It reduced isolated output-head time by 15.1% at 2048 tokens and 15.8% at
4096 tokens in the probe with real weights and synthetic BF16 inputs.
In a separate 2048-token full SFT screen with explicit weights, chunk
512 and pageable offload on both arms (two warmup and four measured
steps), native unreduced CE gave 79.35 tokens/s and 2.889 GiB allocated.
The override gave 84.77 tokens/s and 2.877 GiB. Instrumentation counted
22 and 23 unreduced calls on the two ranks. One short pair cannot
establish a repeatable whole-step improvement.

### AI use in this work

An AI coding assistant inspected the training entry point, drafted scripts,
tests and documentation, ran the experiments and analyzed the results. The
benchmark checks same-rank input digests and packed boundaries, and the
reported results were recomputed from raw per-rank records. A 512-token run
with unrelated GPU activity was excluded and repeated. The FlashAttention
cross-entropy prototype stays experimental because its output-head result
does not establish an end-to-end benefit. The Trainer trace informed the
CPU thread ablation. The repeated experiment holds the chunk fixed to
separate thread effects.
A separate 4096 result below the primary memory target is retained.
No generated optimization was enabled globally.

[issue]: https://github.com/inclusionAI/TorchTurbo/issues/89
[swift-deps]: ../../../scripts/runs/deps/swift_deps.sh
[mfu-table]: ../../../src/torchturbo/engine/metrics/mfu_estimator.py
[ada]: https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30
