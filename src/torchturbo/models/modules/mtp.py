import torch

from torchturbo.utils.flash_attn_utils import cu_seqlens_to_segment_ids


def prepare_mtp_inputs(
    input_ids: torch.LongTensor,
    num_layers: int,
    pad_token_id: int | None = 0,
    cu_seq_lens_q: torch.Tensor | None = None,
    segment_ids: torch.Tensor | None = None,
) -> tuple[torch.LongTensor, torch.BoolTensor]:
    """Build global shifted MTP token IDs and invalid-position masks.

    Each MTP layer ``layer_idx`` (0-indexed, shifting by ``offset = layer_idx + 1``)
    shifts ``input_ids`` left by ``offset`` without crossing packed sample
    boundaries or reading from tail padding. Positions that cross a boundary or
    fall past the sequence end receive ``pad_token_id`` and are marked True in
    ``padding_masks``.

    Returns:
        A ``(shifted_ids, padding_masks)`` tuple, each shaped
        ``[num_layers, batch_size, seq_len]`` so SP slicing slices dim ``-1``
        once.
    """
    pad_id = 0 if pad_token_id is None else int(pad_token_id)
    seq_len = input_ids.size(-1)
    if segment_ids is None and cu_seq_lens_q is not None:
        segment_ids = cu_seqlens_to_segment_ids(cu_seq_lens_q, seq_len).to(
            input_ids.device
        )

    shifted_ids = input_ids.new_full((num_layers, *input_ids.shape), pad_id)
    padding_masks = torch.ones(
        (num_layers, *input_ids.shape), dtype=torch.bool, device=input_ids.device
    )
    for layer_idx in range(num_layers):
        offset = layer_idx + 1
        if offset >= seq_len:
            break
        next_input_ids = input_ids[:, offset:]
        if segment_ids is None:
            shifted_ids[layer_idx, :, :-offset] = next_input_ids
            padding_masks[layer_idx, :, :-offset] = False
        else:
            cur_segment = segment_ids[:, :-offset]
            next_segment = segment_ids[:, offset:]
            # True only when the token is not tail padding (segment 0) and stays in the same sample.
            same_segment = (cur_segment != 0) & (cur_segment == next_segment)
            shifted_ids[layer_idx, :, :-offset] = torch.where(
                same_segment, next_input_ids, pad_id
            )
            padding_masks[layer_idx, :, :-offset] = ~same_segment

    return shifted_ids, padding_masks
