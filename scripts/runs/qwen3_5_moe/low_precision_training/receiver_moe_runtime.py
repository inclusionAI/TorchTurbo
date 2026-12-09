"""Bind FC1 activation recomputation through normal expert module hooks."""
from __future__ import annotations
import torch
from torch.distributed.tensor import DTensor
from torchturbo.models.modules.comm.comm import all_to_all
from torchturbo.ops import ops
from .receiver_quantization import ReceiverScalePlan
from .receiver_grouped_training import ReceiverCombine,expert_order
from .retained_dispatch_activation import RetainedDispatch
from .fused_moe_runtime import FusedMoESchedule

class RecomputeExecution:
    def __init__(self,execution: object) -> None:
        self.execution=execution
        self.plan=execution.plan

    def __call__(self,module: torch.nn.Module,tokens: torch.Tensor,
                 counts: torch.Tensor,probs: torch.Tensor) -> tuple[torch.Tensor,None]:
        execution=self.execution
        w1=module.fc1_linear.weight.to_local() if isinstance(module.fc1_linear.weight,DTensor) else module.fc1_linear.weight
        w2=module.fc2_linear.weight.to_local() if isinstance(module.fc2_linear.weight,DTensor) else module.fc2_linear.weight
        w1=w1.view(module.num_local_experts,module.config.hidden_size,-1)
        w2=w2.view(module.num_local_experts,-1,module.config.hidden_size)
        if module.config.moe_apply_probs_on_input:
            assert module.config.moe_router_topk==1
            tokens=(tokens*probs.unsqueeze(1)).to(tokens.dtype)
            expert_probs=tokens.new_ones((sum(self.plan.recv),1),dtype=probs.dtype)
        else:
            received_probs=all_to_all(self.plan.group,probs,
                execution.output_splits,execution.input_splits)
            expert_probs=expert_order(received_probs.unsqueeze(1),self.plan)
        retain=torch.is_grad_enabled()
        fc1=RetainedDispatch.apply(tokens,w1,self.plan,execution.mode,retain)
        intermediate=module.activation_func_with_probs(fc1,expert_probs)
        output=ReceiverCombine.apply(intermediate,w2,self.plan,execution.mode,retain)
        return output,None

class ReceiverExecutionFactory:
    def __init__(self,original: object,native_groups=None,*,dispatch_output_features: int) -> None:
        self.original=original
        self.native_groups=native_groups
        self.dispatch_output_features=dispatch_output_features

    def __call__(self,dispatcher: object,tokens: torch.Tensor) -> object | None:
        execution=self.original(dispatcher,tokens)
        if execution is None:return None
        plan=execution.plan
        from .native_dispatch_partition import align_plan
        if not align_plan(plan,dispatcher.global_expert_splits,self.dispatch_output_features):
            self.original.used-=1
            self.original.fallback+=1
            return None
        if self.native_groups is not None:
            import torch.distributed as dist
            ranks = tuple(dist.get_process_group_ranks(plan.group))
            plan.native_group = self.native_groups[ranks]
            global_rank = dist.get_global_rank(plan.native_group, dist.get_rank(plan.native_group))
            plan.hcom = plan.native_group._get_backend(torch.device("npu")).get_hccl_comm_name(global_rank)
        plan.receiver_quantizer=ReceiverScalePlan(plan.group,execution.input_splits)
        plan.device_received_counts=execution.received_counts
        plan.device_expert_order=execution.expert_order
        plan.device_rank_order=dispatcher.restore_output_by_local_experts
        plan.device_group_ends=dispatcher.tokens_per_expert.cumsum(0)
        return RecomputeExecution(execution)

class ReceiverPayloadSchedule(FusedMoESchedule):
    def install(self,model: torch.nn.Module) -> list[dict]:
        from .native_communication_groups import NativeCommunicationGroups
        self.native_channels = NativeCommunicationGroups()
        native_groups = self.native_channels.install(model)
        super().install(model)
        for original,factory in zip(self.originals,self.factories,strict=True):
            layer,previous,dispatcher,required=original
            config = layer.experts.quantization_config
            if config is None or not config.enabled:
                factory.mode = "bf16"
            layer.ep_execution_factory=ReceiverExecutionFactory(factory,native_groups,
                dispatch_output_features=int(layer.experts.fc1_linear.weight.shape[-1]))
        return self.groups

    def remove(self):
        super().remove()
        channels = getattr(self, "native_channels", None)
        if channels is not None:
            channels.close()
            self.native_channels = None
