"""Exercise LLaMA-Factory's packed SFT processor and TorchTurbo collator."""

import pytest

pytest.importorskip("llamafactory")

from llamafactory.data.collator import SFTDataCollatorWith4DAttentionMask
from llamafactory.data.processor.supervised import PackedSupervisedDatasetProcessor
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments

from torchturbo.adapters.llamafactory_v0.patches import PackedInputCollatorPatch
from torchturbo.models.deepseek_v41.lf_template import register

from ..deepseek_v41 import chat_tokenizer, conversation


@pytest.mark.parametrize("multiturn", [False, True])
def test_text_sft(multiturn):
    register()
    tokenizer = chat_tokenizer()
    args = DataArguments(template="deepseek_v41", cutoff_len=40, packing=True, neat_packing=True, enable_thinking=False)
    template = get_template_and_fix_tokenizer(tokenizer, args)
    processor = PackedSupervisedDatasetProcessor(
        template=template, tokenizer=tokenizer, processor=None, data_args=args,
    )
    messages, ids, labels = conversation(multiturn)
    system = messages.pop(0)["content"] if multiturn else ""
    rows = processor.preprocess_dataset({
        "_prompt": [messages[:-1]] * 2, "_response": [messages[-1:]] * 2,
        "_system": [system] * 2, "_tools": [""] * 2,
        "_images": [None] * 2, "_videos": [None] * 2, "_audios": [None] * 2,
    })
    assert len(rows["input_ids"]) == 1
    collator = SFTDataCollatorWith4DAttentionMask(tokenizer=tokenizer, template=template)
    patch = PackedInputCollatorPatch()
    patch.patch()
    try:
        batch = collator([{key: values[0] for key, values in rows.items()}])
    finally:
        patch.revert()
    assert batch["cu_seq_lens_q"].tolist() == [0, len(ids), 2 * len(ids)]
    assert batch["input_ids"].tolist() == [ids * 2]
    assert batch["labels"].tolist() == [labels * 2]
