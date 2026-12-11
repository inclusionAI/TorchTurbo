"""Bind validated native fusion schedules to framework-owned MoE routing."""
from dataclasses import dataclass
import numpy as np
import torch
from torch.distributed.tensor import DTensor
from torchturbo.models.modules.comm.comm import all_to_all
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.models.modules.moe.moe_layer import MoELayer
from torchturbo.models.modules.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from torchturbo.ops import ops
from torchturbo.runtime import TurboDevice, get_device_runtime
from .fused_grouped_ep import EPPlan, DispatchGroupedLinear, GroupedLinearCombine

@dataclass
class FusedExpertExecution:
    plan: EPPlan
    mode: str
    received_counts: torch.Tensor
    expert_order: torch.Tensor
    input_splits: tuple[int, ...]
    output_splits: tuple[int, ...]
    probability_sort: str
    dispatch_function: type[torch.autograd.Function] = DispatchGroupedLinear
    combine_function: type[torch.autograd.Function] = GroupedLinearCombine

    def __call__(self, module, tokens, counts, probs):
        weight1 = module.fc1_linear.weight.to_local() if isinstance(module.fc1_linear.weight, DTensor) else module.fc1_linear.weight
        weight2 = module.fc2_linear.weight.to_local() if isinstance(module.fc2_linear.weight, DTensor) else module.fc2_linear.weight
        w1 = weight1.view(module.num_local_experts, module.config.hidden_size, -1)
        w2 = weight2.view(module.num_local_experts, -1, module.config.hidden_size)
        apply_on_input = module.config.moe_apply_probs_on_input
        if apply_on_input:
            assert module.config.moe_router_topk == 1
            tokens = (tokens * probs.unsqueeze(1)).to(tokens.dtype)
            expert_probs = None
        else:
            received_probs = all_to_all(
                self.plan.group, probs, self.output_splits, self.input_splits)
            if self.probability_sort == "fp32_column":
                expert_probs = ops.moe_sort_chunks(
                    received_probs.unsqueeze(1), self.received_counts.reshape(-1),
                    self.expert_order)[0]
            else:
                dummy = torch.empty((received_probs.numel(), 32), device=tokens.device, dtype=tokens.dtype)
                _, expert_probs = ops.moe_sort_chunks(
                    dummy, self.received_counts.reshape(-1), self.expert_order,
                    probs=received_probs)
                expert_probs = expert_probs.unsqueeze(1)
        retain = torch.is_grad_enabled()
        fc1 = self.dispatch_function.apply(tokens, w1, self.plan, self.mode, retain)
        if expert_probs is None:
            expert_probs = torch.ones((fc1.shape[0], 1), device=fc1.device, dtype=probs.dtype)
        intermediate = module.activation_func_with_probs(fc1, expert_probs)
        output = self.combine_function.apply(intermediate, w2, self.plan, self.mode, retain)
        return output, None


class FusedExecutionFactory:
    def __init__(self, mode, probability_sort):
        self.mode = mode
        self.probability_sort = probability_sort
        self.used = self.fallback = 0
        self.dispatch_function = DispatchGroupedLinear
        self.combine_function = GroupedLinearCombine

    def __call__(self, dispatcher, tokens):
        if tokens.dtype not in (torch.bfloat16, torch.float16):
            self.fallback += 1
            return None
        global_counts = dispatcher.global_expert_splits
        if global_counts is None:
            self.fallback += 1
            return None
        world, experts = dispatcher.ep_size, dispatcher.num_local_experts
        width = min(32, 256 // world)
        matrix = global_counts.reshape(world, world, experts)
        # Native fusion requires positive send/receive rows on every rank.
        # All ranks inspect the same count matrix before selecting a schedule.
        for start in range(0, experts, width):
            loads = matrix[:, :, start:start + width].sum(axis=2)
            if not (np.all(loads.sum(axis=0) > 0) and np.all(loads.sum(axis=1) > 0)):
                self.fallback += 1
                return None
        rank = torch.distributed.get_rank(dispatcher.ep_group)
        send = global_counts[rank].reshape(-1).tolist()
        first = dispatcher.local_expert_indices[0]
        recv = global_counts[:, first:first + experts].reshape(-1).tolist()
        plan = EPPlan(send, recv, dispatcher.ep_group)
        input_splits = tuple(sum(send[i * experts:(i + 1) * experts]) for i in range(world))
        output_splits = tuple(sum(recv[i * experts:(i + 1) * experts]) for i in range(world))
        self.used += 1
        return FusedExpertExecution(
            plan, self.mode, dispatcher.num_global_tokens_per_local_expert,
            dispatcher.sort_input_by_local_experts, input_splits, output_splits,
            self.probability_sort, self.dispatch_function, self.combine_function)


class FusedMoESchedule:
    def __init__(self, probability_sort="fp32_column"):
        self.probability_sort = probability_sort
        self.originals = []
        self.factories = []
        self.groups = []

    def install(self, model):
        assert get_device_runtime().turbo_device == TurboDevice.NPU
        for name, layer in model.named_modules():
            if not isinstance(layer, MoELayer):
                continue
            experts = layer.experts
            if not isinstance(experts, GroupedMLP) or experts.use_te:
                continue
            if type(experts).forward is not GroupedMLP.forward:
                continue
            if layer.expert_parallel_size not in (2, 4, 8, 16, 32, 64, 128, 256):
                continue
            if not isinstance(layer.token_dispatcher, MoEAlltoAllTokenDispatcher):
                continue
            if not 0 < layer.config.hidden_size < 65536:
                continue
            if not 0 < layer.config.moe_ffn_hidden_size * (2 if layer.config.gated_linear_unit else 1) < 65536:
                continue
            config = experts.quantization_config
            if config is None:
                mode = "bf16"
            elif config.format == "hif8" and config.dgrad and config.wgrad:
                mode = "hif8"
            else:
                continue
            factory = FusedExecutionFactory(mode, self.probability_sort)
            dispatcher = layer.token_dispatcher
            self.originals.append((layer, layer.ep_execution_factory,
                                   dispatcher, dispatcher.requires_expert_splits))
            layer.ep_execution_factory = factory
            dispatcher.requires_expert_splits = True
            self.factories.append(factory)
            self.groups.append({"module": name, "mode": mode,
                                "local_experts": layer.num_local_experts})
        return self.groups

    def remove(self):
        for layer, factory, dispatcher, required in self.originals:
            layer.ep_execution_factory = factory
            dispatcher.requires_expert_splits = required
        self.originals.clear()
