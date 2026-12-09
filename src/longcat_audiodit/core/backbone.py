"""DiT backbones for NAR and block-autoregressive speech generation."""

from __future__ import annotations
import torch
from torch import nn
from longcat_audiodit.core.modules import TimestepEmbedding, AdaLayerNormZero_Final, CrossDiTBlock2, AdaLN_MLP, ConvNeXtV2Block, Qwen2RotaryEmbedding, DiTBlock
from einops import rearrange
from torch.utils import checkpoint as gradient_checkpoint


class Embedder(nn.Module):
    def __init__(self, indim, outdim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(indim, outdim),
            nn.SiLU(),
            nn.Linear(outdim, outdim),
        )
    def forward(self, x, mask=None):
        if mask is not None:
            x = x.masked_fill(rearrange(mask.logical_not(), 'b t -> b t 1'), 0.0)
        x = self.proj(x)
        if mask is not None:
            x = x.masked_fill(rearrange(mask.logical_not(), 'b t -> b t 1'), 0.0)
        return x


class CrossDiT(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth=8,
        heads=8,
        dim_head=64,
        ff_mult=4,
        text_dim=512,
        gradient_checkpointing=False,
        long_skip=False,
        long_skip_layer=None,
    ):
        super().__init__()
        latent_dim = 64
        self.time_embed = TimestepEmbedding(dim)
        self.input_embed = Embedder(latent_dim, dim)

        self.text_embed = Embedder(text_dim, dim)

        self.rotary_embed = Qwen2RotaryEmbedding(dim_head, 2048, base=100000)


        self.dim = dim
        self.gradient_checkpointing = gradient_checkpointing
        self.long_skip = long_skip
        self.long_skip_layer = long_skip_layer if long_skip else None

        self.transformer_blocks = nn.ModuleList(
            CrossDiTBlock2(dim=dim, heads=heads, dim_head=dim_head, ff_mult=ff_mult)
            for _ in range(depth)
        )

        self.norm_out = AdaLayerNormZero_Final(dim)  # final modulation
        self.proj_out = nn.Linear(dim, latent_dim)


        self.adaln_global_mlp = AdaLN_MLP(dim, dim*6, bias=True)

        self.text_conv_layer = nn.Sequential(*[
            ConvNeXtV2Block(dim, dim * 2) for _ in range(4)
        ])

        self.latent_embed = Embedder(latent_dim, dim)
        self.latent_cond_embedder = Embedder(dim*2, dim)

        self.initialize_weights()

    def initialize_weights(self):
        # Start the global AdaLN modulation at zero.
        nn.init.constant_(self.adaln_global_mlp.mlp[-1].weight, 0)
        nn.init.constant_(self.adaln_global_mlp.mlp[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.norm_out.linear.weight, 0)
        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.norm_out.linear.bias, 0)
        nn.init.constant_(self.proj_out.bias, 0)

        # time/text embed
        for m in self.time_embed.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
                if hasattr(m, 'bias'):
                    nn.init.constant_(m.bias, 0)
        for m in self.text_embed.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
                if hasattr(m, 'bias'):
                    nn.init.constant_(m.bias, 0)


    def forward(
        self,
        x,  # [B, T, F]
        text: int["b n d"],
        text_len,
        time: float["b"] | float[""],
        mask: bool["b n"] | None = None,  # noqa: F722
        cond_mask = None, # text mask
        latent_cond = None
    ):
        # cast input to model dtype
        dtype = next(self.parameters()).dtype
        x = x.to(dtype)
        text = text.to(dtype)
        time = time.to(dtype)

        batch = x.shape[0]
        text_seq_len = text.shape[1]
        if time.ndim == 0:
            time = time.repeat(batch)

        # prepare text
        t = self.time_embed(time)
        text = self.text_embed(text, cond_mask)
        text = self.text_conv_layer(text)
        if cond_mask is not None:
            text = text.masked_fill(rearrange(cond_mask.logical_not(), 'b t -> b t 1'), 0.0)

        # prepare emb
        x = self.input_embed(x, mask) # [B, T, F]
        latent_cond = latent_cond.to(dtype)
        latent_cond = self.latent_embed(latent_cond, mask)
        x = self.latent_cond_embedder(torch.cat([x, latent_cond], dim=-1))

        if self.long_skip:
            x_clone = x.clone()

        # rope
        seq_len = x.shape[1]
        rope = self.rotary_embed(x, seq_len)
        cond_rope = self.rotary_embed(text, text_seq_len)

        # global adaln
        text_mean = text.sum(1) / rearrange(text_len, 'b -> b 1')
        norm_cond = t + text_mean
        adaln_mlp_out = self.adaln_global_mlp(norm_cond)

        # transformer
        for i, block in enumerate(self.transformer_blocks):
            if self.gradient_checkpointing:
                x = gradient_checkpoint.checkpoint(
                    block, x=x, cond=text, mask=mask, cond_mask=cond_mask,
                    rope=rope, cond_rope=cond_rope, adaln_global_out=adaln_mlp_out,
                    use_reentrant=False
                )
            else:
                x = block(
                    x=x, cond=text, mask=mask, cond_mask=cond_mask,
                    rope=rope, cond_rope=cond_rope, adaln_global_out=adaln_mlp_out,
                )
            if self.long_skip_layer == i + 1:
                x = x + x_clone


        if self.long_skip:
            x = x + x_clone

        # output
        x = self.norm_out(x, norm_cond)
        output = self.proj_out(x)
        return dict(last_hidden_state=output)


class BlockDiT(nn.Module):
    def __init__(
        self,
        *,
        dim,
        depth=8,
        heads=8,
        dim_head=64,
        ff_mult=4,
        text_dim=512,
        gradient_checkpointing=False,
        long_skip=False,
    ):
        super().__init__()
        self.time_embed = TimestepEmbedding(dim)
        self.input_embed = Embedder(64, dim)

        self.text_embed = Embedder(text_dim, dim)

        self.rotary_embed = Qwen2RotaryEmbedding(dim_head, 4096, base=100000)


        self.dim = dim
        self.gradient_checkpointing = gradient_checkpointing
        self.long_skip = long_skip

        self.transformer_blocks = nn.ModuleList(
            DiTBlock(dim=dim, heads=heads, dim_head=dim_head, ff_mult=ff_mult)
            for _ in range(depth)
        )

        self.norm_out = AdaLayerNormZero_Final(dim)  # final modulation

        self.proj_out = nn.Linear(dim, 64)

        self.adaln_global_mlp = AdaLN_MLP(dim, dim*6, bias=True)

        self.text_conv_layer = nn.Sequential(*[
            ConvNeXtV2Block(dim, dim * 2) for _ in range(4)
        ])


        self.initialize_weights()

    def initialize_weights(self):
        # Start the global AdaLN modulation at zero.
        nn.init.constant_(self.adaln_global_mlp.mlp[-1].weight, 0)
        nn.init.constant_(self.adaln_global_mlp.mlp[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.norm_out.linear.weight, 0)
        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.norm_out.linear.bias, 0)
        nn.init.constant_(self.proj_out.bias, 0)

        # time/text embed
        for m in self.time_embed.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
                if hasattr(m, 'bias'):
                    nn.init.constant_(m.bias, 0)
        for m in self.text_embed.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
                if hasattr(m, 'bias'):
                    nn.init.constant_(m.bias, 0)


    def forward(
        self,
        x,  # [B, T, F]
        text: int["b n d"],
        text_len,
        time: float["b"] | float[""],
        mask: bool["b n"] | None = None,  # noqa: F722
        cond_mask = None, # text mask
        latent_cond = None,
        clean_time = None,
        text_time = None,
        block_mask = None,
    ):
        # cast input to model dtype
        dtype = next(self.parameters()).dtype
        x = x.to(dtype)
        noisy_time = time.to(dtype)
        clean_time = clean_time.to(dtype)

        batch = x.shape[0]
        text_seq_len = text.shape[1]
        has_text = text_seq_len > 0

        if has_text:
            text = text.to(dtype)
            text_time = text_time.to(dtype)
            time = torch.cat([text_time, clean_time, noisy_time], dim=-1) # [B, T']
        else:
            time = torch.cat([clean_time, noisy_time], dim=-1) # [B, T']

        # prepare text
        t = self.time_embed(rearrange(time, 'b t -> (b t)'))
        t = rearrange(t, '(b t) f -> b t f', b=batch)

        if has_text:
            text = self.text_embed(text, cond_mask)
            text = self.text_conv_layer(text)
            if cond_mask is not None:
                text = text.masked_fill(rearrange(cond_mask.logical_not(), 'b t -> b t 1'), 0.0)

        # prepare emb
        x = self.input_embed(x, mask) # [B, T, F]
        seq_len = x.shape[1]

        if latent_cond is not None:
            latent_cond = latent_cond.to(dtype)
            latent_cond = self.input_embed(latent_cond, mask) # [B, T, F]


        # make input
        parts = []
        if has_text:
            parts.append(text)
        if latent_cond is not None:
            parts.append(latent_cond)
        parts.append(x)
        x = torch.cat(parts, dim=1) # [B, T', F]

        if self.long_skip:
            x_clone = x.clone()

        # rope
        rope = self.rotary_embed(x, seq_len)
        rope_parts_cos = []
        rope_parts_sin = []
        if has_text:
            cond_rope = self.rotary_embed(text, text_seq_len)
            rope_parts_cos.append(cond_rope[0])
            rope_parts_sin.append(cond_rope[1])
        if latent_cond is not None:
            latent_rope = self.rotary_embed(latent_cond, latent_cond.shape[1])
            rope_parts_cos.append(latent_rope[0])
            rope_parts_sin.append(latent_rope[1])
        rope_parts_cos.append(rope[0])
        rope_parts_sin.append(rope[1])
        full_rope = (
            torch.cat(rope_parts_cos, dim=0),
            torch.cat(rope_parts_sin, dim=0),
        )

        # global adaln
        norm_cond = t
        adaln_mlp_out = self.adaln_global_mlp(norm_cond) # [B, T', F]

        # transformer
        for block in self.transformer_blocks:
            if self.gradient_checkpointing:
                x = gradient_checkpoint.checkpoint(
                    block, x=x, adaln_global_out=adaln_mlp_out,
                    block_mask=block_mask, full_rope=full_rope,
                    use_reentrant=False
                )
            else:
                x = block(x=x, adaln_global_out=adaln_mlp_out,
                        block_mask=block_mask, full_rope=full_rope)

        if self.long_skip:
            x = x + x_clone
        # get noisy token output
        x = x[:, -seq_len:] # [B, T, F]
        norm_cond_out = norm_cond[:, -seq_len:]
        # output
        x = self.norm_out(x, norm_cond_out)
        output = self.proj_out(x)
        return dict(last_hidden_state=output)

    def infer(
        self,
        x,  # [B, T, F]
        time: float["b"] | float[""],
        mask: bool["b n"] | None = None,
        block_mask = None,
        position = None,
        kv_cache = None,
        grad_checkpoint = False,
    ):
        # cast input to model dtype
        dtype = next(self.parameters()).dtype
        x = x.to(dtype)

        time = time.to(dtype)
        batch= x.shape[0]


        # prepare time
        t = self.time_embed(rearrange(time, 'b t -> (b t)'))
        t = rearrange(t, '(b t) f -> b t f', b=batch)

        # prepare emb
        x = self.input_embed(x, mask) # [B, T, F]
        seq_len = x.shape[1]


        if self.long_skip:
            x_clone = x.clone()

        # rope
        full_rope = self.rotary_embed.forward_with_position(x, position)

        # global adaln
        norm_cond = t
        adaln_mlp_out = self.adaln_global_mlp(norm_cond) # [B, T', F]

        # transformer
        # Note: gradient checkpointing is normally unsafe here because the KV cache is
        # stateful (later blocks append to it). It is only enabled when the caller passes
        # grad_checkpoint=True AND a *frozen* (read-only, update=False) cache snapshot, so
        # that backward recomputation re-reads exactly the same context as the forward pass.
        use_ckpt = grad_checkpoint and self.gradient_checkpointing and torch.is_grad_enabled()
        for i, block in enumerate(self.transformer_blocks):
            if use_ckpt:
                def _run_block(x_in, _i=i, _block=block):
                    with kv_cache.activate_cache(_i, update=False):
                        return _block(x=x_in, adaln_global_out=adaln_mlp_out,
                                block_mask=block_mask, full_rope=full_rope, kv_cache=kv_cache)
                x = gradient_checkpoint.checkpoint(_run_block, x, use_reentrant=False)
            else:
                with kv_cache.activate_cache(i, update=False):
                    x = block(x=x, adaln_global_out=adaln_mlp_out,
                            block_mask=block_mask, full_rope=full_rope, kv_cache=kv_cache)

        if self.long_skip:
            x = x + x_clone
        # get noisy token output
        x = x[:, -seq_len:] # [B, T, F]
        norm_cond_out = norm_cond[:, -seq_len:]
        # output
        x = self.norm_out(x, norm_cond_out)
        output = self.proj_out(x)
        return dict(last_hidden_state=output)

    def prefill_cache(
        self,
        text,
        latent_cond,
        clean_time,
        text_time,
        block_mask,
        clean_pos,
        text_pos,
        kv_cache,
    ):
        # cast input to model dtype
        dtype = next(self.parameters()).dtype
        mask = cond_mask = None

        clean_time = clean_time.to(dtype)
        batch = clean_time.shape[0]

        if text_time is not None:
            text_time = text_time.to(dtype)
            time = torch.cat([text_time, clean_time], dim=-1) # [B, T']
        else:
            time = clean_time

        # prepare time
        t = self.time_embed(rearrange(time, 'b t -> (b t)'))
        t = rearrange(t, '(b t) f -> b t f', b=batch)

        # prepare text
        if text is not None:
            text = text.to(dtype)
            text = self.text_embed(text, cond_mask)
            text = self.text_conv_layer(text)
            if cond_mask is not None:
                text = text.masked_fill(rearrange(cond_mask.logical_not(), 'b t -> b t 1'), 0.0)

        # prepare emb
        if latent_cond is not None:
            latent_cond = latent_cond.to(dtype)
            latent_cond = self.input_embed(latent_cond, mask) # [B, T, F]


        # make input
        buf, rope_pos = [], []
        if latent_cond is not None:
            buf = [latent_cond] + buf
            rope_pos = [clean_pos] + rope_pos
        if text is not None:
            buf = [text] + buf
            rope_pos = [text_pos] + rope_pos
        x = torch.cat(buf, dim=1) # [B, T', F]
        rope_pos = torch.cat(rope_pos, dim=-1)

        if self.long_skip:
            x_clone = x.clone()

        # rope
        full_rope = self.rotary_embed.forward_with_position(x, rope_pos)

        # global adaln
        norm_cond = t
        adaln_mlp_out = self.adaln_global_mlp(norm_cond) # [B, T', F]

        # transformer
        for i, block in enumerate(self.transformer_blocks):
            with kv_cache.activate_cache(i, update=True):
                if self.gradient_checkpointing:
                    x = gradient_checkpoint.checkpoint(
                        block, x=x, adaln_global_out=adaln_mlp_out,
                        block_mask=block_mask, full_rope=full_rope, kv_cache=kv_cache,
                        use_reentrant=False
                    )
                else:
                    x = block(x=x, adaln_global_out=adaln_mlp_out,
                            block_mask=block_mask, full_rope=full_rope, kv_cache=kv_cache)

        if self.long_skip:
            x = x + x_clone
        return
