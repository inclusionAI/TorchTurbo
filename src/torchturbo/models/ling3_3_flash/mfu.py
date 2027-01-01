"""Retain Bailing's FLOP convention with explicit hybrid attention layouts."""
from torchturbo.models.bailing_moe_v3_vl.mfu import BailingMoeV3VLFlops


class Ling33FlashFlops(BailingMoeV3VLFlops):
    def _cfg(self, *keys, default=None):
        value = super()._cfg(*keys, default=default)
        if keys == ("layer_group_size",):
            # The parent casts the legacy interval to int. For explicit
            # layouts _layer_is_mla reads the original list instead.
            if len(value) != self.num_layers or any(x not in (0, 1) for x in value):
                raise ValueError("Expected one KDA/MLA flag per decoder layer")
            self._layout = tuple(value)
            return 1
        return value

    def _layer_is_mla(self, layer_idx):
        return self._layout[layer_idx] == 0
