"""Numerical kernels for LongCat-AudioDiT2.

Portions are adapted from F5-TTS and the Transformers Qwen2 RoPE implementation.
"""

from __future__ import annotations
import math
from typing import Optional
import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange
from torch.nn.attention import SDPBackend, sdpa_kernel


class NanError(Exception):
    def __init__(self, message):
        super().__init__(message)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """
        FP32 Root mean square normalization
        Args:
            x(Tensor): Shape [B, T, F]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class SinusPositionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, scale=1000):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device).float() * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class Qwen2RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=4096, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device)
                / self.dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings,
            device=self.inv_freq.device,
            dtype=torch.get_default_dtype(),
        )
    
    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=torch.int64
        ).type_as(self.inv_freq)

        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )
        
    def forward_with_position(self, x, position_ids):
        seq_len = position_ids.max().item()
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        
        return (
            self.cos_cached[position_ids].to(dtype=x.dtype),
            self.sin_cached[position_ids].to(dtype=x.dtype),
        )


def rotate_half_qwen2(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_qwen2_rotary_emb(x, freqs_cis):
    """
    Apply rotary embeddings to input tensors using the given frequency tensor. This function applies rotary embeddings
    to the given query or key 'x' tensors using the provided frequency tensor 'freqs_cis'. The input tensors are
    reshaped as complex numbers, and the frequency tensor is reshaped for broadcasting compatibility. The resulting
    tensors contain rotary embeddings and are returned as real tensors.

    Args:
        x (`torch.Tensor`):
            Query or key tensor to apply rotary embeddings. [B, H, S, D]
        freqs_cis (`Tuple[torch.Tensor]`): Precomputed frequency tensor for complex exponentials.
            Supports both [S, D] (shared across batch) and [B, S, D] (per-item positions).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Tuple of modified query tensor and key tensor with rotary embeddings.
    """
    cos, sin = freqs_cis
    cos, sin = cos.to(x.device), sin.to(x.device)
    if cos.ndim == 2:
        # [S, D] → [1, 1, S, D] for broadcasting with [B, H, S, D]
        cos = cos[None, None]
        sin = sin[None, None]
    elif cos.ndim == 3:
        # [B, S, D] → [B, 1, S, D] for broadcasting with [B, H, S, D]
        cos = cos[:, None]
        sin = sin[:, None]

    x_rotated = rotate_half_qwen2(x)
    out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)

    return out


class GRN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=1, keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        dilation: int = 1,
        kernel_size: int = 7,
        bias = True,
        eps = 1e-6,
    ):
        super().__init__()
        padding = (dilation * (kernel_size - 1)) // 2
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=padding, groups=dim, dilation=dilation, bias=bias
        )  # depthwise conv
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.pwconv1 = nn.Linear(dim, intermediate_dim, bias=bias)  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.SiLU()
        self.grn = GRN(intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = x.transpose(1, 2)  # b n d -> b d n
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # b d n -> b n d
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        return residual + x


class AdaLN_MLP(nn.Module):
    def __init__(self, indim, outdim, bias=True):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(indim, outdim, bias=bias),
        )
    
    def forward(self, x):
        return self.mlp(x)


class AdaLayerNormZero_Final(nn.Module):
    def __init__(self, dim, bias=True, eps=1e-6):
        super().__init__()

        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 2, bias=bias)

        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)

    def forward(self, x, emb):
        emb = self.linear(self.silu(emb))
        scale, shift = torch.chunk(emb, 2, dim=-1)

        x = self.norm(x.float()).type_as(x)
        if scale.ndim == 2:
            x = x * (1 + scale)[:, None, :] + shift[:, None, :]
        else:
            x = x * (1 + scale) + shift
        return x


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, dropout=0.0, approximate: str = "none", bias=True):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim

        activation = nn.GELU(approximate=approximate)
        project_in = nn.Sequential(nn.Linear(dim, inner_dim, bias=bias), activation)
        self.ff = nn.Sequential(project_in, nn.Dropout(dropout), nn.Linear(inner_dim, dim_out, bias=bias))

    def forward(self, x):
        return self.ff(x)


class Attention(nn.Module):
    def __init__(
        self,
        processor: JointAttnProcessor | AttnProcessor,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        context_dim: Optional[int] = None,  # if not None -> joint attention
        context_pre_only=None,
        bias=True,
        qk_norm=False,
        eps=1e-6,
    ):
        super().__init__()

        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("Attention equires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

        self.processor = processor

        self.dim = dim
        self.heads = heads
        self.inner_dim = dim_head * heads
        self.dropout = dropout

        self.context_dim = context_dim
        self.context_pre_only = context_pre_only
        self.qk_norm = qk_norm

        self.to_q = nn.Linear(dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=bias)
        
        if qk_norm:
            self.q_norm = RMSNorm(self.inner_dim, eps=eps)
            self.k_norm = RMSNorm(self.inner_dim, eps=eps)

        if self.context_dim is not None:
            self.to_k_c = nn.Linear(context_dim, self.inner_dim, bias=bias)
            self.to_v_c = nn.Linear(context_dim, self.inner_dim, bias=bias)
            self.to_q_c = nn.Linear(context_dim, self.inner_dim, bias=bias)
            if qk_norm:
                self.q_norm_c = RMSNorm(self.inner_dim, eps=eps)
                self.k_norm_c = RMSNorm(self.inner_dim, eps=eps)

        self.to_out = nn.ModuleList([])
        self.to_out.append(nn.Linear(self.inner_dim, dim, bias=bias))
        self.to_out.append(nn.Dropout(dropout))

        if self.context_dim is not None:
            self.to_out_c = nn.ModuleList([])
            self.to_out_c.append(nn.Linear(self.inner_dim, context_dim, bias=bias))
            self.to_out_c.append(nn.Dropout(dropout))

    def forward(
        self,
        x: float["b n d"],  # noised input x  # noqa: F722
        c: float["b n d"] = None,  # context c  # noqa: F722
        mask: bool["b n"] | None = None,  # noqa: F722
        c_mask = None,
        rope=None,  # rotary position embedding for x
        c_rope=None,  # rotary position embedding for c
        kv_cache=None,
    ) -> torch.Tensor:
        if c is not None:
            return self.processor(self, x, c=c, mask=mask,
                                  c_mask=c_mask, rope=rope,
                                  c_rope=c_rope,
                                  kv_cache=kv_cache)
        else:
            return self.processor(self, x, mask=mask, rope=rope,
                                  kv_cache=kv_cache)


class CrossAttention(nn.Module):
    def __init__(
        self,
        processor: CrossAttnProcessor,
        qdim: int,
        kvdim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias=True,
        qk_norm=False,
        eps=1e-6,
    ):
        super().__init__()

        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("Attention equires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

        self.processor = processor

        self.qdim = qdim
        self.kvdim = kvdim
        self.heads = heads
        self.inner_dim = dim_head * heads
        self.dropout = dropout
        self.qk_norm = qk_norm

        self.to_q = nn.Linear(qdim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(kvdim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(kvdim, self.inner_dim, bias=bias)

        self.to_out = nn.ModuleList([])
        self.to_out.append(nn.Linear(self.inner_dim, qdim, bias=bias))
        self.to_out.append(nn.Dropout(dropout))
        
        # qk norm
        if qk_norm:
            self.q_norm = RMSNorm(self.inner_dim, eps=eps)
            self.k_norm = RMSNorm(self.inner_dim, eps=eps)
    def forward(
        self,
        x: float["b n d"],  # noised input x  # noqa: F722
        cond,
        mask: bool["b n"] | None = None,  # noqa: F722
        cond_mask = None,
        rope=None,  # rotary position embedding for x
        cond_rope=None,  # rotary position embedding for c
    ) -> torch.Tensor:
        return self.processor(self, x, cond, mask=mask, cond_mask=cond_mask, rope=rope, cond_rope=cond_rope)


class AttnProcessor:
    def __init__(self):
        pass

    def __call__(
        self,
        attn: Attention,
        x: float["b n d"],  # noised input x  # noqa: F722
        mask: bool["b n"] | None = None,  # noqa: F722
        rope=None,  # rotary position embedding
        kv_cache=None,
    ) -> torch.FloatTensor:
        batch_size = x.shape[0]

        # `sample` projections.
        query = attn.to_q(x)
        key = attn.to_k(x)
        value = attn.to_v(x)
        
        if attn.qk_norm:
            query = attn.q_norm(query)
            key = attn.k_norm(key)

        # attention
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # apply rotary position embedding
        if rope is not None:
            query = apply_qwen2_rotary_emb(query, rope)
            key = apply_qwen2_rotary_emb(key, rope)

        # mask. e.g. inference got a batch with different target durations, mask out the padding
        if mask is not None:
            attn_mask = mask
            attn_mask = attn_mask.unsqueeze(1).unsqueeze(1)  # 'b n -> b 1 1 n'
            attn_mask = attn_mask.expand(batch_size, attn.heads, query.shape[-2], key.shape[-2])
        else:
            attn_mask = None
            
        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        x = x.to(query.dtype)

        # linear proj
        x = attn.to_out[0](x)
        # dropout
        x = attn.to_out[1](x)

        return x


class AttnProcessorWithMask:
    def __init__(self):
        pass
    def __call__(
        self,
        attn: Attention,
        x: float["b n d"],
        mask: bool["b n n"] | None = None,
        rope=None,
        kv_cache=None,
    ) -> torch.FloatTensor:
        batch_size = x.shape[0]

        # projection
        query = attn.to_q(x)
        key = attn.to_k(x)
        value = attn.to_v(x)
        
        if attn.qk_norm:
            query = attn.q_norm(query)
            key = attn.k_norm(key)

        # attention
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # apply rotary position embedding
        if rope is not None:
            query = apply_qwen2_rotary_emb(query, rope)
            key = apply_qwen2_rotary_emb(key, rope)

        if kv_cache is not None:
            key = kv_cache.apply_and_update_key(key)
            value = kv_cache.apply_and_update_value(value)

        # mask. e.g. inference got a batch with different target durations, mask out the padding
        if mask is not None:
            attn_mask = rearrange(mask, 'b t1 t2 -> b 1 t1 t2')
            attn_mask = attn_mask.expand(batch_size, attn.heads, query.shape[-2], key.shape[-2])
        else:
            attn_mask = None
            
        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        x = x.to(query.dtype)

        # linear proj
        x = attn.to_out[0](x)
        # dropout
        x = attn.to_out[1](x)
        return x


class JointAttnProcessor:
    def __init__(self):
        pass
    def __call__(
        self,
        attn: Attention,
        x: float["b n d"],
        c: float["b n d"],
        mask: bool["b n"] | None = None,
        c_mask: bool["b n"] | None = None,
        rope=None,
        c_rope=None,
    ):
        batch_size = x.shape[0]
        seq_len, cond_len = x.shape[1], c.shape[1]
        
        # proj x
        query = attn.to_q(x)
        key = attn.to_k(x)
        value = attn.to_v(x)
        
        if attn.qk_norm:
            query = attn.q_norm(query)
            key = attn.k_norm(key)
            
        # proj c
        query_c = attn.to_q_c(c)
        key_c = attn.to_k_c(c)
        value_c = attn.to_v_c(c)
        if attn.qk_norm:
            query_c = attn.q_norm_c(query_c)
            key_c = attn.k_norm_c(key_c)

        # attention
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2) # [b, h, t, f]
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        
        query_c = query_c.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key_c = key_c.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value_c = value_c.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # apply rotary position embedding
        if rope is not None:
            query = apply_qwen2_rotary_emb(query, rope)
            key = apply_qwen2_rotary_emb(key, rope)
        
        if c_rope is not None:
            query_c = apply_qwen2_rotary_emb(query_c, c_rope)
            key_c = apply_qwen2_rotary_emb(key_c, c_rope)
        
        # concatenate c and x
        query = torch.cat([query_c, query], dim=2)  # [b, h, t+cond_t, f]
        key = torch.cat([key_c, key], dim=2)
        value = torch.cat([value_c, value], dim=2)

        attn_mask = None
            
        if query.dtype == torch.float32:
            x = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        else:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                x = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        x = x.to(query.dtype)
        
        # recover to c and x
        c, x = torch.split(x, [cond_len, seq_len], dim=1)

        # x proj out
        x = attn.to_out[0](x) # linear
        x = attn.to_out[1](x) # dropout
        
        # c proj out
        c = attn.to_out_c[0](c)
        c = attn.to_out_c[1](c)

        if mask is not None:
            mask = mask.unsqueeze(-1)
            x = x.masked_fill(~mask, 0.0)
        
        if c_mask is not None:
            c_mask = c_mask.unsqueeze(-1)
            c = c.masked_fill(~c_mask, 0.0)
        return x, c


class CrossAttnProcessor:
    def __init__(self):
        pass

    def __call__(
        self,
        attn: Attention,
        x,
        cond,
        mask=None,
        cond_mask=None,
        rope=None,  # rotary position embedding
        cond_rope=None,
    ) -> torch.FloatTensor:
        batch_size = x.shape[0]

        # `sample` projections.
        inp = x
        query = attn.to_q(x)
        key = attn.to_k(cond)
        value = attn.to_v(cond)
        
        if attn.qk_norm:
            query = attn.q_norm(query)
            key = attn.k_norm(key)

        # attention
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # apply rotary position embedding
        if rope is not None:
            query = apply_qwen2_rotary_emb(query, rope)
        if cond_rope is not None:
            key = apply_qwen2_rotary_emb(key, cond_rope)

        if mask is not None:
            # Mask padded text keys without fully masking padded query rows.
            attn_mask = cond_mask.unsqueeze(1).expand(-1, mask.shape[1], -1)
            attn_mask = attn_mask.unsqueeze(1)  #  b qlen klen -> b 1 qlen klen
            attn_mask = attn_mask.expand(batch_size, attn.heads, query.shape[-2], key.shape[-2])
        else:
            attn_mask = None
        
        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        x = x.to(query.dtype)

        # linear proj
        if torch.isnan(x).any():
            x = attn.to_out[0](x)
            raise NanError("NaN in attention output, please check the input and parameters.")
        else:
            x = attn.to_out[0](x)
        # dropout
        x = attn.to_out[1](x)

        return x


def modulate(x, scale, shift, eps=1e-6):
    """
    LayerNorm w/o affine, and modulate the input tensor x with scale and shift.
    Args:
        x (torch.Tensor): [B, T, F] Input tensor to be modulated.
        scale (torch.Tensor): [B, F] or [B, T, F], Scale tensor.
        shift (torch.Tensor): [B, F] or [B, T, F], Shift tensor.
        eps (float, optional): Epsilon value for numerical stability in layer normalization. Defaults to 1e-6.
    Returns:
        torch.Tensor: Modulated tensor.
    """
    x = F.layer_norm(x.float(), (x.shape[-1],), eps=eps).type_as(x)
    if scale.ndim == 2:
        return x * (1 + scale[:, None]) + shift[:, None]
    else:
        return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, ff_mult=4):
        super().__init__()
        self.adaln_scale_shift = nn.Parameter(torch.randn(dim * 6) / dim**0.5)
        self.attn = Attention(
            processor=AttnProcessorWithMask(),
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            qk_norm=True,
        )

        self.ff = FeedForward(dim=dim, mult=ff_mult, approximate="tanh")

    def forward(self, x, adaln_global_out, block_mask=None, full_rope=None, kv_cache=None):
        adaln_global_out = adaln_global_out + rearrange(self.adaln_scale_shift, 'f -> 1 1 f')
        gate_sa, scale_sa, shift_sa, gate_ffn, scale_ffn, shift_ffn = torch.chunk(adaln_global_out, 6, dim=-1)

        norm = modulate(x, scale_sa, shift_sa)

        # attention
        attn_output = self.attn(x=norm, mask=block_mask, rope=full_rope, kv_cache=kv_cache)

        # process attention output for input x
        if gate_sa.ndim == 2:
            gate_sa = rearrange(gate_sa, 'b n -> b 1 n')
        x = x + gate_sa * attn_output

        # ffn
        norm = modulate(x, scale_ffn, shift_ffn)
        ff_output = self.ff(norm)
        if gate_ffn.ndim == 2:
            gate_ffn = rearrange(gate_ffn, 'b n -> b 1 n')
        x = x + gate_ffn * ff_output
        return x


class CrossDiTBlock2(nn.Module):
    def __init__(self, dim, heads, dim_head, ff_mult=4):
        super().__init__()
        self.adaln_scale_shift = nn.Parameter(torch.randn(dim * 6) / dim**0.5)
        self.attn = Attention(
            processor=AttnProcessor(),
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            qk_norm=True,
        )
        self.cross_attn = CrossAttention(
            processor=CrossAttnProcessor(),
            qdim=dim,
            kvdim=dim,
            heads=heads,
            dim_head=dim_head,
            qk_norm=True,
        )

        self.ff = FeedForward(dim=dim, mult=ff_mult, approximate="tanh")

    def forward(self, x, cond, mask=None, cond_mask=None, rope=None, cond_rope=None, adaln_global_out=None):
        adaln_global_out = adaln_global_out + rearrange(self.adaln_scale_shift, 'f -> 1 f')
        gate_sa, scale_sa, shift_sa, gate_ffn, scale_ffn, shift_ffn = torch.chunk(adaln_global_out, 6, dim=-1)

        norm = modulate(x, scale_sa, shift_sa)
        
        # attention
        attn_output = self.attn(x=norm, mask=mask, rope=rope)

        # process attention output for input x
        if gate_sa.ndim == 2:
            gate_sa = rearrange(gate_sa, 'b n -> b 1 n')
        x = x + gate_sa * attn_output
        # cross attn
        cross_out = self.cross_attn(
            x=x, cond=cond, mask=mask, cond_mask=cond_mask, rope=rope, cond_rope=cond_rope
        )
        x = x + cross_out

        # ffn
        norm = modulate(x, scale_ffn, shift_ffn)
        ff_output = self.ff(norm)
        if gate_ffn.ndim == 2:
            gate_ffn = rearrange(gate_ffn, 'b n -> b 1 n')
        x = x + gate_ffn * ff_output
        return x


class TimestepEmbedding(nn.Module):
    def __init__(self, dim, freq_embed_dim=256):
        super().__init__()
        self.time_embed = SinusPositionEmbedding(freq_embed_dim)
        self.time_mlp = nn.Sequential(nn.Linear(freq_embed_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, timestep: float["b"]):  # noqa: F821
        time_hidden = self.time_embed(timestep)
        time_hidden = time_hidden.to(timestep.dtype)
        time = self.time_mlp(time_hidden)  # b d
        return time
