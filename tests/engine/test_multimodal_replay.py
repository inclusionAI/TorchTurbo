"""Packed actor routing, including post-fusion SP and synchronized validation."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import EngineConfig
from torchturbo.engine.core import TorchTurboEngine
from torchturbo.engine.metrics import MetricTracker
from torchturbo.engine.routing_replay import validate_replay_batch
from torchturbo.models.base import TurboVLMModel
from torchturbo.models.modules.attention.ulysses import (
    SequenceParallelInputSlicingSpec,
    patch_forward_for_sp_input_slicing,
)
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.moe_layer import BaseMoELayer, MoERuntimeInputs
from torchturbo.models.modules.moe.router import TopKRouter


class _Layer(BaseMoELayer):
    def __init__(self, index):
        nn.Module.__init__(self)
        self.layer_number = index
        self._runtime_inputs = MoERuntimeInputs()
        self.router = TopKRouter(MoEConfig(
            hidden_size=4, num_moe_experts=4, moe_router_topk=2,
            moe_router_score_function="sigmoid",
        ), layer_number=index)
        with torch.no_grad():
            self.router.weight.copy_(torch.eye(4))
        self.seen = []

    def forward(self, hidden_states, input_ids=None):
        assert self.router.router_replay is self._runtime_inputs.router_replay
        self.seen.append(self.router.router_replay)
        probs, _, _, _ = self.router(hidden_states)
        return probs.reshape_as(hidden_states)


class _Model(TurboVLMModel, nn.Module):
    def __init__(self, reentrant):
        super().__init__()
        self.config = PretrainedConfig(
            num_hidden_layers=3, first_k_dense_replace=1, num_nextn_predict_layers=0,
            dspark_block_size=0, dspark_num_layers=0,
        )
        self.config.model_type = "bailing_hybrid"
        self.embedding = nn.Embedding(4, 4)
        self.layers = nn.ModuleList([_Layer(1), _Layer(2)])
        self.reentrant = reentrant

    def get_sequence_parallel_input_slicing_spec(self):
        return SequenceParallelInputSlicingSpec(
            self, _Model.decode, forward_name="decode", sliced_inputs=(("inputs_embeds", 1),)
        )

    def decode(self, inputs_embeds):
        def route(hidden):
            return sum(layer(hidden) for layer in self.layers)

        if self.reentrant is None:
            return route(inputs_embeds)
        return checkpoint(route, inputs_embeds, use_reentrant=self.reentrant)

    def forward(self, input_ids, pixel_values, image_grid_thw, **kwargs):
        assert "rollout_expert_ids" not in kwargs
        assert image_grid_thw.tolist() == [[1, 2, 2]]
        hidden = self.embedding(input_ids)
        hidden = hidden.masked_scatter((input_ids == 3).unsqueeze(-1), pixel_values)
        return SimpleNamespace(logits=self.decode(inputs_embeds=hidden))


def _engine(mode="replace", reentrant=None, size=1, rank=0):
    torch.manual_seed(73)
    engine = object.__new__(TorchTurboEngine)
    engine.config = EngineConfig.from_dict({"moe": {"routing_replay_mode": mode}})
    engine.model = _Model(reentrant)
    engine.metric_tracker = MetricTracker()
    engine.backend = object.__new__(FSDP2Backend)
    info = {"sp_group": dist.group.WORLD, "sp_rank": rank, "sp_size": size}
    engine.backend.get_sp_info = lambda: info
    engine.get_dp_info = lambda: {"dp_size": 1}
    patch_forward_for_sp_input_slicing(engine.model.get_sequence_parallel_input_slicing_spec(), **info)
    return engine


def _packed(engine):
    ids = torch.zeros(7, 3, 2, dtype=torch.int16)
    ids[:, 1] = torch.tensor([[i % 4, (i + 1) % 4] for i in range(7)])
    ids[:, 2] = torch.tensor([3, 1])
    ids[-1] = -1
    mb = {
        "input_ids": torch.tensor([1, 3, 3, 3, 3, 2, 0]),
        "cu_seqlens": torch.tensor([0, 7], dtype=torch.int32),
        "pixel_values": (torch.arange(16).view(4, 4) / 16).requires_grad_(),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "rollout_expert_ids": ids,
    }
    return {"orig_mb": mb, "padded_mb": engine.prepare_packed_micro_batch(mb, [7])}


def _train(engine, items, **kwargs):
    engine.forward_backward_batch(
        items, process_fn=lambda logits, ctx, fn: fn(logits),
        loss_fn=lambda logits: logits.square().sum(),
        loss_weight_fn=lambda _: torch.tensor(1.), **kwargs,
    )


@pytest.mark.parametrize("mode", ["disabled", "replace"])
def test_repeated_logprobs_and_training_cleanup(mode):
    engine = _engine(mode)
    item = _packed(engine)
    padded = item["padded_mb"]
    padded["rollout_expert_ids"] = padded["rollout_expert_ids"].flatten(1)
    layer = engine.model.layers[0]
    previous = MoERuntimeInputs(accumulate_tokens_per_expert=False)
    layer.set_runtime_inputs(previous)
    reference = engine.compute_logprobs([item])
    assert not engine.metric_tracker.counts
    assert layer._runtime_inputs is previous
    assert layer.router.router_replay is None

    def loss(logprobs, entropy, mb_input):
        torch.testing.assert_close(logprobs, reference)
        assert not layer._runtime_inputs.accumulate_tokens_per_expert
        assert layer._runtime_inputs.padding_mask is None
        return -logprobs.sum()

    engine.forward_backward_batch(
        [item], process_fn=None, loss_fn=loss, loss_weight_fn=lambda _: torch.tensor(1.),
    )
    assert layer._runtime_inputs is previous
    assert layer.router.router_replay is None
    assert layer.seen
    if mode == "disabled":
        assert all(replay is None for replay in layer.seen)
    else:
        assert all(replay is not None for replay in layer.seen)
    assert not engine.metric_tracker.counts


def test_all_missing_shard_uses_dynamic_routes():
    engine = _engine()
    item = _packed(engine)
    item["padded_mb"]["rollout_expert_ids"].fill_(-1)
    reference = _engine("disabled")
    torch.testing.assert_close(
        engine.compute_logprobs([item]), reference.compute_logprobs([item]),
    )


@pytest.mark.parametrize("model_type", ["bailing_hybrid", "bailing_moe_v3_vl", "deepseek_v4"])
def test_partial_moe_replacement_is_rejected(model_type):
    engine = _engine()
    engine.model.config.model_type = model_type
    engine.model.config.first_k_dense_replace = 1
    if model_type == "deepseek_v4":
        engine.model.layers.insert(0, _Layer(0))
    item = _packed(engine)
    engine.model.layers[-1] = nn.Identity()
    with pytest.raises(ValueError, match="decoder columns"):
        engine.compute_logprobs([item])


@pytest.mark.parametrize("model_type,dspark", [
    ("bailing_hybrid", False), ("bailing_moe_v3_vl", False),
    ("deepseek_v4", False), ("deepseek_v4", True),
])
def test_replay_uses_absolute_columns_and_skips_prediction_layers(model_type, dspark):
    engine = _engine()
    config = engine.model.config
    config.model_type = model_type
    config.num_nextn_predict_layers = 0 if dspark else 1
    if dspark:
        config.dspark_block_size = 4
        config.dspark_num_layers = 1
    layers = engine.model.layers
    layers[0], layers[1] = layers[1], layers[0]
    item = _packed(engine)
    ids = item["padded_mb"]["rollout_expert_ids"]
    if model_type == "deepseek_v4":
        layers.append(_Layer(0))
        ids[:, 0] = ids[:, 1]
    prediction = _Layer(3)
    layers.append(prediction)
    engine.compute_logprobs([item])
    assert prediction.seen == [None]
    for layer in layers[:-1]:
        replay = layer.seen[0]
        torch.testing.assert_close(replay.topk_indices, ids[:, layer.layer_number])
        assert replay.missing_rows is layers[0].seen[0].missing_rows


def test_replay_missing_rows_are_local_to_each_microbatch():
    engine = _engine()
    items = []
    for length, missing in [(3, []), (5, [1, 4]), (2, [0, 1]), (4, [2])]:
        tokens = torch.arange(length)
        ids = torch.tensor([0, 1]).expand(length, 3, 2).clone()
        if missing:
            ids[missing] = -1
        items.append({
            "orig_mb": {"input_ids": tokens},
            "padded_mb": {"input_ids": tokens.unsqueeze(0), "rollout_expert_ids": ids},
        })
    replays = validate_replay_batch(engine.model, items, engine.config.moe.routing_replay_mode, 1)
    assert [r.missing_rows.tolist() for r in replays] == [[], [1, 4], [0, 1], [2]]


@pytest.mark.parametrize("duplicate", [False, True])
def test_prediction_layer_numbers_are_checked_before_exclusion(duplicate):
    engine = _engine()
    engine.model.config.num_nextn_predict_layers = 1
    prediction = _Layer(3)
    engine.model.layers.append(prediction)
    if duplicate:
        engine.model.layers.append(_Layer(3))
    else:
        prediction.router.layer_number = 1
    with pytest.raises(ValueError, match="layer number"):
        engine.compute_logprobs([_packed(engine)])
    assert not engine.model.layers[0].seen


def test_replay_rejects_reordered_prefix(monkeypatch):
    engine = _engine()
    prepare = engine.backend.prepare_inputs

    def reorder(model, inputs):
        result = prepare(model, inputs)
        result["input_ids"].copy_(result["input_ids"].flip(-1))
        return result

    monkeypatch.setattr(engine.backend, "prepare_inputs", reorder)
    item = _packed(engine)
    with pytest.raises(ValueError, match="token prefix"):
        engine.compute_logprobs([item])
    assert not engine.model.layers[0].seen


def test_no_replay_layers():
    engine = _engine()
    item = _packed(engine)
    engine.model.layers = nn.ModuleList()
    with pytest.raises(ValueError, match="replayable"):
        engine.compute_logprobs([item])


def test_forward_only_and_exception_restore_inputs():
    engine = _engine()
    item = _packed(engine)
    layer = engine.model.layers[0]
    previous = layer._runtime_inputs
    _train(engine, [item], forward_only=True)
    assert layer._runtime_inputs is previous
    assert layer.router.weight.grad is None

    def fail(logits, ctx, loss_fn):
        for module in engine.model.layers:
            assert module.router.router_replay is module._runtime_inputs.router_replay
            torch.testing.assert_close(
                module.router.router_replay.topk_indices,
                ctx["rollout_expert_ids"][:, module.layer_number],
            )
        raise RuntimeError("loss error")

    with pytest.raises(RuntimeError, match="loss error"):
        engine.forward_backward_batch(
            [item], process_fn=fail, loss_fn=None, loss_weight_fn=lambda _: torch.tensor(1.),
        )
    assert layer._runtime_inputs is previous
    for module in engine.model.layers:
        assert module._runtime_inputs.router_replay is None
        assert module.router.router_replay is None


@pytest.mark.parametrize("error", [
    "missing", "duplicate", "range", "partial", "float", "bool", "layers", "topk",
    "unmapped", "duplicate_index", "out_of_bounds", "different_experts", "mismatch",
    "negative", "unsupported",
])
def test_reject_bad_replay_before_forward(error):
    engine = _engine()
    items = [_packed(engine), _packed(engine)]
    mb = items[1]["padded_mb"]
    ids = mb["rollout_expert_ids"]
    layer = engine.model.layers[1]
    if error == "missing":
        del mb["rollout_expert_ids"]
    elif error == "duplicate":
        ids[1, 1] = 0
    elif error == "range":
        ids[1, 1, 0] = 4
    elif error == "partial":
        ids[1, 1] = -1
    elif error in ("float", "bool"):
        mb["rollout_expert_ids"] = ids.float() if error == "float" else ids.bool()
    elif error == "layers":
        mb["rollout_expert_ids"] = ids[:, :-1]
    elif error == "topk":
        mb["rollout_expert_ids"] = ids[..., :1]
    elif error == "different_experts":
        layer.router.config.num_moe_experts = 3
    elif error == "unsupported":
        engine.model.config.model_type = "unsupported"
    elif error == "mismatch":
        layer.router.layer_number = 1
    else:
        numbers = {"unmapped": None, "duplicate_index": 1, "out_of_bounds": 3, "negative": -1}
        layer.layer_number = numbers[error]
        layer.router.layer_number = layer.layer_number
    with pytest.raises(ValueError):
        _train(engine, items)
    assert not engine.model.layers[0].seen


def _sp_worker(rank, init_file):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        engine = _engine(size=2, rank=rank)
        items = [_packed(engine), _packed(engine)]
        if rank == 1:
            items[1]["padded_mb"]["rollout_expert_ids"][0, 2] = 0
        with pytest.raises(ValueError):
            _train(engine, items)
        assert not engine.model.layers[0].seen

        for mode in ("disabled", "replace"):
            reference = _engine(mode)
            ref_item = _packed(reference)
            _train(reference, [ref_item])
            for reentrant in (None, False, True):
                engine = _engine(mode, reentrant, 2, rank)
                item = _packed(engine)
                padded = item["padded_mb"]
                assert padded["input_ids"].shape == (1, 8)
                assert padded["pixel_values"] is item["orig_mb"]["pixel_values"]
                expected = F.pad(item["orig_mb"]["rollout_expert_ids"], (0, 0, 0, 0, 0, 1), value=-1)
                expected = expected.chunk(2)[rank]
                torch.testing.assert_close(padded["rollout_expert_ids"], expected)
                valid = 4 if rank == 0 else 3
                engine.forward_backward_batch(
                    [item], process_fn=lambda logits, ctx, fn: logits[:valid].square().sum(),
                    loss_fn=None, loss_weight_fn=lambda _: torch.tensor(1.),
                )
                for layer in engine.model.layers:
                    assert layer._runtime_inputs.router_replay is None
                    assert layer.router.router_replay is None
                    assert layer.seen
                    for replay in layer.seen:
                        if mode == "disabled":
                            assert replay is None
                        else:
                            torch.testing.assert_close(replay.topk_indices, expected[:, layer.layer_number])
                            assert replay.missing_rows.tolist() == ([] if rank == 0 else [2, 3])
                for actual, ref in (
                    (engine.model.embedding.weight, reference.model.embedding.weight),
                    (padded["pixel_values"], ref_item["padded_mb"]["pixel_values"]),
                ):
                    dist.all_reduce(actual.grad)
                    torch.testing.assert_close(actual.grad, ref.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_post_fusion_replay_and_rank_failure(tmp_path):
    mp.spawn(_sp_worker, args=(str(tmp_path / "r3_init"),), nprocs=2, join=True)
