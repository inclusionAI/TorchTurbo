"""ModelOutput field-default contract for the MTP-bearing Bailing models.

``ModelOutput.__post_init__`` rejects any field after the first whose default is
not literally ``None``; the error text blames "required fields", which makes a
``= False`` default look like a dataclass mistake rather than a transformers
constraint. The check only fires when an instance is built, so a bad default
survives import time and every unit test that never runs a forward pass -- it
surfaces on the first ``train_step`` on the cluster.
"""

import dataclasses

import pytest
import torch

from torchturbo.models.bailing_hybrid.modeling_bailing_moe_v3 import (
    MoEV3CausalLMOutputWithPast,
)
from torchturbo.models.bailing_moe_v3_vl.modeling_bailing_moe_v3_vl import (
    BailingMoeV3VLCausalLMOutputWithPast,
)


@pytest.mark.parametrize(
    "output_cls",
    [BailingMoeV3VLCausalLMOutputWithPast, MoEV3CausalLMOutputWithPast],
    ids=["bailing_moe_v3_vl", "bailing_hybrid"],
)
class TestMtpOutputContract:
    def test_fields_after_the_first_default_to_none(self, output_cls):
        offenders = [
            field.name
            for field in dataclasses.fields(output_cls)[1:]
            if field.default is not None
        ]

        assert offenders == [], (
            f"{output_cls.__name__} fields {offenders} must default to None: "
            "ModelOutput rejects any later field whose default is not None"
        )

    def test_forward_shaped_output_constructs(self, output_cls):
        """Build the output the way ``forward`` does, MTP fields included."""
        names = [field.name for field in dataclasses.fields(output_cls)]
        kwargs = {name: None for name in names}
        kwargs.update(
            loss=torch.zeros(()),
            logits=torch.zeros(1),
            mtp_logits=(torch.zeros(1),),
            mtp_detach_from_backbone=False,
        )
        kwargs = {name: value for name, value in kwargs.items() if name in names}

        output = output_cls(**kwargs)

        assert output.mtp_detach_from_backbone is False
        assert output.to_tuple()[0] is not None
