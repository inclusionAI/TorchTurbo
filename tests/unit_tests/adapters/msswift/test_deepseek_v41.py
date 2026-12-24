"""Check real Swift template registration, supervision and packed boundaries."""

import pytest
import torch

pytest.importorskip("swift")

from swift.model import MODEL_MAPPING, ModelInfo
from swift.template import get_template

from torchturbo.adapters.msswift.inputs_bridging import SwiftInputCollator
from torchturbo.adapters.msswift.model_registry import register_turbo_models_to_swift
from torchturbo.models.deepseek_v41 import DeepseekV41Config

from ..deepseek_v41 import chat_tokenizer, conversation


@pytest.mark.parametrize("multiturn", [False, True])
def test_text_sft(multiturn):
    register_turbo_models_to_swift()
    tokenizer = chat_tokenizer()
    tokenizer.model_info = ModelInfo(
        "turbo_deepseek_v41", ".", torch.bfloat16, 128, None, 0,
        config=DeepseekV41Config(), task_type="causal_lm",
    )
    tokenizer.model_meta = MODEL_MAPPING["turbo_deepseek_v41"]
    template = get_template(tokenizer, template_type="deepseek_v41", enable_thinking=False, padding_free=True)
    template.set_mode("train")
    messages, ids, labels = conversation(multiturn)
    samples = [template.encode({"messages": messages}, return_length=True) for _ in range(2)]
    assert samples[0]["input_ids"] == ids
    assert samples[0]["labels"] == labels
    batch = SwiftInputCollator(template.data_collator, template)(samples)
    assert batch["cu_seq_lens_q"].tolist() == [0, len(ids), 2 * len(ids)]
    assert batch["input_ids"].tolist() == [ids * 2]
    assert batch["labels"].tolist() == [labels * 2]
