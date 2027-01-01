"""LoRA target selection for the native Ling MLA parameters."""

import pytest

peft = pytest.importorskip("peft")


@pytest.mark.parametrize("trainable", [False, True])
@pytest.mark.parametrize(
    "variant,projection,targets",
    [
        ("realistic", "q_b_proj", "all-linear"),
        ("realistic", "q_b_proj", ["q_b_proj", "wq_b", "wk"]),
        ("base", "q_proj", ["q_proj", "wq_b", "wk"]),
    ],
)
def test_lora_excludes_indexer(trainable, variant, projection, targets):
    from torchturbo.engine.peft import apply_peft
    from torchturbo.models.ling3_3_flash.model import (
        TurboLing33FlashForConditionalGeneration,
    )

    from .fixtures import make_variant_vlm_config

    config = make_variant_vlm_config(
        variant, indexer_trainable=trainable, dsa_indexer_loss_coeff=0.1 if trainable else 0.0
    )
    model = TurboLing33FlashForConditionalGeneration(config)
    adapted = apply_peft(model, peft.LoraConfig(r=2, target_modules=targets))
    params = dict(adapted.named_parameters())
    indexer = {k: p for k, p in params.items() if ".indexer." in k}
    assert indexer and all("lora_" not in k and p.requires_grad == trainable for k, p in indexer.items())
    assert any(f"{projection}.lora_A" in k and p.requires_grad for k, p in params.items())
    for suffix in ("w_kc", "w_vc"):
        weights = [p for k, p in params.items() if k.endswith(f".attention.{suffix}")]
        assert weights and all(not p.requires_grad for p in weights)
