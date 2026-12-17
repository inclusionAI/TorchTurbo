"""Ordinary Torch CSA2 oracle for the effective weights exposed by FSDP2."""

import torch
from torch.nn import functional as F


def torch_csa2(x, wkv, wgate, norm, lengths, eps):
    # Cast each projection's inputs once so gradients round at the same leaf boundaries.
    kv = F.linear(x[0].float(), wkv.float())
    scores = F.linear(x[0].float(), wgate.float())
    parts = []
    start = 0
    for length in lengths:
        stop = start + length // 2 * 2
        values = kv[start:stop].reshape(-1, 2, norm.numel())
        gates = scores[start:stop].reshape_as(values)
        parts.append((values * gates.softmax(dim=1)).sum(dim=1))
        start += length
    pooled = torch.cat(parts).to(x.dtype)
    values = pooled.float()
    inverse_rms = (values.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (values * inverse_rms * norm.float()).to(x.dtype).unsqueeze(0), pooled
