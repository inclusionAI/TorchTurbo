"""Sender-side HiFloat8 payloads with receiver-equivalent per-tensor scales.

This prototype must pass the native capability and distributed precision
references before it is enabled in any timing or acceptance run.
"""
from __future__ import annotations
from functools import lru_cache
import torch
import torch.distributed as dist

@lru_cache(maxsize=None)
def _native_zero_scale(device: torch.device, dtype: torch.dtype, limit: float) -> torch.Tensor:
    from torchao_npu.ops.npu import hifloat8_dynamic_quant
    _, scale = hifloat8_dynamic_quant(torch.zeros((1,128),device=device,dtype=dtype),
                                    dst_type_max=limit)
    return scale.reshape(1)

def row_absolute_max(inputs: torch.Tensor) -> torch.Tensor:
    """Keep AMP from promoting the full activation during absolute-max reduction."""
    with torch.autocast(device_type="npu",enabled=False):
        return torch.linalg.vector_norm(inputs,ord=float("inf"),dim=1).float()

def destination_maxima(row_amax: torch.Tensor, lengths: tuple[int,...]) -> torch.Tensor:
    """Reduce known contiguous destination segments using native NPU reductions."""
    values = []
    offset = 0
    for length in lengths:
        block = row_amax.narrow(0,offset,length)
        values.append(block.amax() if length else row_amax.new_zeros(()))
        offset += length
    return torch.stack(values)

class ReceiverScalePlan:
    """Hold only routing indices; calibration remains fresh for every call."""
    def __init__(self, group: dist.ProcessGroup, input_splits: tuple[int,...]) -> None:
        self.group = group
        self.input_splits = input_splits
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        assert len(input_splits) == self.world
        self.destinations: torch.Tensor | None = None
        self.overlap_weight_preparation = False

    def quantize(self, inputs: torch.Tensor, limit: float) -> tuple[torch.Tensor,torch.Tensor]:
        import torch_npu
        assert inputs.ndim == 2 and inputs.shape[0] == sum(self.input_splits)
        if self.destinations is None:
            self.destinations = torch.repeat_interleave(
                torch.arange(self.world,device=inputs.device),
                torch.tensor(self.input_splits,device=inputs.device),
                output_size=inputs.shape[0])
        row_amax = row_absolute_max(inputs)
        destination_amax = destination_maxima(row_amax,self.input_splits)
        dist.all_reduce(destination_amax,op=dist.ReduceOp.MAX,group=self.group)
        scale = destination_amax / limit
        scale = torch.where(destination_amax == 0,
                            _native_zero_scale(inputs.device,inputs.dtype,limit),scale)
        payload = torch_npu.npu_quantize(
            inputs.contiguous(),scale[self.destinations],None,
            torch_npu.hifloat8,axis=0,div_mode=True)
        return payload,scale[self.rank:self.rank+1]

    def begin_quantization(self, inputs: torch.Tensor, limit: float) -> PendingReceiverQuantization:
        """Launch MAX asynchronously before independent weight preparation."""
        assert inputs.ndim == 2 and inputs.shape[0] == sum(self.input_splits)
        if self.destinations is None:
            self.destinations = torch.repeat_interleave(
                torch.arange(self.world, device=inputs.device),
                torch.tensor(self.input_splits, device=inputs.device),
                output_size=inputs.shape[0])
        row_amax = row_absolute_max(inputs)
        maxima = destination_maxima(row_amax, self.input_splits)
        with torch.profiler.record_function("flow::quantization::destination_max_start"):
            work = dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=self.group, async_op=True)
        PENDING_COUNTERS["begun"] += 1
        return PendingReceiverQuantization(inputs, maxima, work, self.destinations, self.rank, limit)

PENDING_COUNTERS = dict(begun=0, finished=0, activation_preparation=0)

class PendingReceiverQuantization:
    """Wait for destination maxima only when the FP8 payload is consumed."""

    def __init__(self, inputs: torch.Tensor, maxima: torch.Tensor, work,
                 destinations: torch.Tensor, rank: int, limit: float) -> None:
        self.inputs = inputs
        self.maxima = maxima
        self.work = work
        self.destinations = destinations
        self.rank = rank
        self.limit = limit
        self.finished = False

    def finish(self) -> tuple[torch.Tensor, torch.Tensor]:
        import torch_npu
        if self.finished:
            raise RuntimeError("Receiver quantization was already consumed")
        with torch.profiler.record_function("flow::quantization::destination_max_wait"):
            self.work.wait()
        scale = self.maxima / self.limit
        scale = torch.where(self.maxima == 0,
                            _native_zero_scale(self.inputs.device, self.inputs.dtype, self.limit), scale)
        payload = torch_npu.npu_quantize(
            self.inputs.contiguous(), scale[self.destinations], None,
            torch_npu.hifloat8, axis=0, div_mode=True)
        self.finished = True
        PENDING_COUNTERS["finished"] += 1
        return payload, scale[self.rank:self.rank + 1]
