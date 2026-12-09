"""Block-attention masks and end-of-prediction detection."""

from __future__ import annotations
import torch
from einops import rearrange


def make_block_mask_remainder(C, N, B):
    total_len = C + N + N
    remainder = N % B
    n_blocks = (N + B - 1) // B

    if remainder == 0:
        block_sizes = [B] * n_blocks
    else:
        block_sizes = [remainder] + [B] * (n_blocks - 1)
    block_idx_clean = torch.cat([
        torch.full((block_sizes[0],), 0, dtype=torch.long),
        *[torch.full((sz,), b+1, dtype=torch.long) for b, sz in enumerate(block_sizes[1:])]
    ])
    block_idx_noisy = block_idx_clean.clone()
    token_types = torch.cat([
        torch.zeros(C, dtype=torch.long), # text
        torch.ones(N, dtype=torch.long), # clean
        torch.full((N,), 2, dtype=torch.long) # noisy
    ])
    block_idx = torch.cat([
        torch.full((C,), -1, dtype=torch.long),
        block_idx_clean,
        block_idx_noisy
    ])

    i = torch.arange(total_len).unsqueeze(1)
    j = torch.arange(total_len).unsqueeze(0)
    type_i = token_types[i]
    type_j = token_types[j]
    block_i = block_idx[i]
    block_j = block_idx[j]

    mask_text = (type_i == 0) & (type_j == 0)
    mask_clean = (type_i == 1) & (
        (type_j == 0) | ((type_j == 1) & (block_j <= block_i))
    )
    mask_noisy = (type_i == 2) & (
        (type_j == 0) | ((type_j == 2) & (block_j == block_i)) | ((type_j == 1) & (block_j < block_i))
    )
    mask = mask_text | mask_clean | mask_noisy
    return mask


def make_infer_block_mask_remainder(C, N1, B):
    # this function is only for text and clean tokens, so no N2, as inference does not require make noisy mask 
    total_len = C + N1
    remainder = N1 % B
    n_blocks = (N1 + B - 1) // B

    if remainder == 0:
        block_sizes = [B] * n_blocks
    else:
        block_sizes = [remainder] + [B] * (n_blocks - 1)
    block_idx_clean = torch.cat([
        torch.full((block_sizes[0],), 0, dtype=torch.long),
        *[torch.full((sz,), b+1, dtype=torch.long) for b, sz in enumerate(block_sizes[1:])]
    ])
    token_types = torch.cat([
        torch.zeros(C, dtype=torch.long), # text
        torch.ones(N1, dtype=torch.long), # clean
    ])
    block_idx = torch.cat([
        torch.full((C,), -1, dtype=torch.long),
        block_idx_clean,
    ])

    i = torch.arange(total_len).unsqueeze(1)
    j = torch.arange(total_len).unsqueeze(0)
    type_i = token_types[i]
    type_j = token_types[j]
    block_i = block_idx[i]
    block_j = block_idx[j]

    mask_text = (type_i == 0) & (type_j == 0)
    mask_clean = (type_i == 1) & (
        (type_j == 0) | ((type_j == 1) & (block_j <= block_i))
    )
    mask = mask_text | mask_clean
    return mask


def make_eop_frame(latent_dim, dtype, device):
    eop_frame = torch.ones(latent_dim, dtype=dtype, device=device)
    eop_frame[:latent_dim//2] = -1
    return eop_frame


def detect_eop_wavvae(latent, threshold=0.2):
    # Compare each latent frame with the EOP template.
    eop = make_eop_frame(latent.shape[-1], latent.dtype, latent.device)
    eop = rearrange(eop, 'f -> 1 1 f').expand(latent.shape[0], latent.shape[1], -1)
    l1_dist = (latent - eop).abs().mean(dim=-1)  # [B, T]
    
    mask = l1_dist <= threshold
    idx = torch.nonzero(mask, as_tuple=False)

    if idx.numel() == 0:
        return None
    else:
        first_i = idx[0, 1].item()
        return first_i
