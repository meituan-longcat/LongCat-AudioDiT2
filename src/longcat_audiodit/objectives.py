"""NFT velocity objective; rewards/advantages are detached external observations."""
from __future__ import annotations

import torch


def nft_loss(prediction, old, reference, xt, clean, time, advantage, mask,
             *, beta=1., advantage_clip=5., negative=True, reference_weight=0.):
    if beta <= 0 or advantage_clip <= 0:
        raise ValueError("beta and advantage_clip must be positive")
    clean, old, advantage = clean.detach(), old.detach(), advantage.detach()
    count = mask.sum(dim=(1, 2)).clamp(min=1) * clean.shape[-1]
    r = torch.clamp(advantage.clamp(-advantage_clip, advantage_clip) / advantage_clip / 2 + .5, 0, 1)

    def branch(velocity):
        estimated = xt + (1 - time) * velocity
        with torch.no_grad():
            scale = ((estimated.double() - clean.double()).abs() * mask).sum(
                dim=(1, 2), keepdim=True) / count.view(-1, 1, 1)
            scale = scale.clamp(min=1e-5)
        squared = ((estimated - clean) ** 2 / scale.float()) * mask
        return squared.sum(dim=(1, 2)) / count

    positive = branch(beta * prediction + (1 - beta) * old)
    loss = r * positive / beta
    if negative:
        loss = loss + (1 - r) * branch((1 + beta) * old - beta * prediction) / beta
    loss = (loss * advantage_clip).mean()
    if reference_weight:
        if reference is None:
            raise ValueError("Reference prediction is required for reference regularization")
        reference_mse = (((prediction - reference.detach()) ** 2) * mask).sum(dim=(1, 2)) / count
        loss = loss + reference_weight * reference_mse.mean()
    return loss
