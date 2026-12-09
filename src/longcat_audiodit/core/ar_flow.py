"""AR flow sampling with separate conditional and unconditional caches."""

from __future__ import annotations
import torch
from longcat_audiodit.core.bcfm_utils import detect_eop_wavvae, make_infer_block_mask_remainder
from longcat_audiodit.core.utils import apg_forward, MomentumBuffer
from longcat_audiodit.core.kv_cache import BCFMKVCache


class ARFlowSampler:
    @torch.no_grad()
    def sample_generator_cfg(
        self,
        text, text_len,
        *,
        latent_cond=None,
        latent_cond_len=None,
        steps=16,
        cfg_strength=1.0,
        cfg_start_t=0.2,
        guidance_method="cfg",
        apg_momentum=-0.3,
        apg_eta=0.5,
        apg_norm_threshold=0.0,
        min_gen_blocks=2,
        max_eop_retries=50,
        max_block_eop_retries=0,
    ):
        """Batch block-AR generation with dual KV-cache for CFG/APG.

        Uncond branch: empty KV-cache (no text, no prompt), only generated latent is cached.

        Anti abnormal-EOP guard (two layers, both gated by ``min_gen_blocks > 1``):

        1. Block-level resampling (``max_block_eop_retries > 0``, preferred): while a
           block is still in the premature zone (would stop an active item before
           ``min_gen_blocks`` generated blocks), the block alone is resampled with
           fresh noise until no active item emits an EOP, up to
           ``max_block_eop_retries`` extra attempts, keeping the generated prefix.
           Exact: ``infer`` is read-only on both KV caches (``update=False``); blocks
           are only committed via ``prefill_cache`` after acceptance, and the stateful
           APG momentum buffer is snapshotted/restored around each attempt.
        2. Whole-sequence re-inference (``max_eop_retries``, fallback): if a block
           still trips a premature EOP after its resamples, the whole generation is
           re-run with fresh noise, keeping each item's longest attempt.

        ``min_gen_blocks <= 1`` disables both.

        Args:
            text: [B, T_text, D] conditional text embedding
            text_len: [B] valid text lengths
            latent_cond: [B, T_prompt_max, F] prompt latent (right-padded)
            latent_cond_len: [B] actual prompt lengths
            steps: int, number of ODE steps per block
            cfg_strength: float, CFG/APG guidance strength
            cfg_start_t: float, only apply guidance when t > this value
            guidance_method: "cfg" or "apg"
            apg_momentum: float, APG momentum buffer parameter
            apg_eta: float, APG eta parameter
            apg_norm_threshold: float, APG norm threshold

        Returns:
            full_sample: [B, T_gen, F] generated latent (synthesis only)
            decode_lens: [B] lengths for decoding (up to EOP, exclusive)
            train_lens: [B] lengths for training loss (includes full EOP block)
        """
        self.eval()
        S = self.block_size
        B, device = text.shape[0], text.device
        dtype = text.dtype
        latent_dim = self.hparams.num_mels

        text_seq_len = text.shape[1]
        latent_len = latent_cond.shape[1] if latent_cond is not None else 0

        if latent_cond_len is None:
            latent_cond_len = torch.full((B,), latent_len, dtype=torch.long, device=device)

        # Per-item max generation blocks
        prompt_blocks_per_item = (latent_cond_len + S - 1) // S  # [B]
        max_gen_blocks_per_item = self.max_blocks - prompt_blocks_per_item  # [B]
        max_blocks = max_gen_blocks_per_item.max().item()

        n_steps = steps
        step_size = 1.0 / n_steps

        min_gen_blocks = int(min_gen_blocks or 0)
        max_eop_retries = int(max_eop_retries)
        max_block_eop_retries = int(max_block_eop_retries)

        # ---- noise-independent setup (computed once, reused across retries) ----
        text_time = torch.full((B, text_seq_len), self.text_time, dtype=dtype, device=device)
        clean_time = torch.ones(B, latent_len, dtype=dtype, device=device)

        if latent_len > 0:
            prefill_mask = make_infer_block_mask_remainder(text_seq_len, latent_len, S).to(device)
        else:
            prefill_mask = torch.ones(text_seq_len, text_seq_len, dtype=torch.bool, device=device)
        prefill_mask = prefill_mask.unsqueeze(0).expand(B, -1, -1)

        # Mask out padding
        text_valid = torch.arange(text_seq_len, device=device).unsqueeze(0) < text_len.unsqueeze(1)
        latent_valid = torch.arange(latent_len, device=device).unsqueeze(0) < latent_cond_len.unsqueeze(1)
        col_valid = torch.cat([text_valid, latent_valid], dim=1).unsqueeze(1)
        prefill_mask = prefill_mask & col_valid

        # Per-item positions
        text_pos = torch.arange(text_seq_len, device=device).unsqueeze(0).expand(B, -1)
        clean_pos = torch.arange(latent_len, device=device).unsqueeze(0).expand(B, -1)

        prefill_col_valid = torch.cat([text_valid, latent_valid], dim=1)  # [B, C+N]

        use_cfg = cfg_strength > 1e-5

        def _generate_once():
            # APG momentum buffer is stateful -> fresh per attempt
            apg_buffer = None
            if guidance_method == "apg" and cfg_strength > 1e-5:
                apg_buffer = MomentumBuffer(momentum=apg_momentum)

            # --- Conditional KV-cache prefill ---
            kvcache = BCFMKVCache()
            self.transformer.prefill_cache(
                text=text, latent_cond=latent_cond,
                clean_time=clean_time, text_time=text_time,
                block_mask=prefill_mask, text_pos=text_pos, clean_pos=clean_pos,
                kv_cache=kvcache,
            )

            # --- Unconditional KV-cache prefill (for CFG) ---
            cfg_kvcache = None
            if use_cfg:
                # Uncond branch: no prefill at all (no text, no prompt in KV-cache)
                # Only generated latent blocks are cached incrementally
                cfg_kvcache = BCFMKVCache()
                # Uncond position starts from 0 (no prompt)
                cfg_position = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)  # [B, S]
                cfg_cur_latent_len = 0

            # --- Block-AR generation loop ---
            output_blocks = []
            position = latent_cond_len.unsqueeze(1) + torch.arange(S, device=device).unsqueeze(0)  # [B, S]
            cur_latent_len = latent_len

            finished = torch.zeros(B, dtype=torch.bool, device=device)
            decode_lens = torch.zeros(B, dtype=torch.long, device=device)
            train_lens = torch.zeros(B, dtype=torch.long, device=device)
            # Generated block index at which each item emitted EOP (-1 => never / truncated)
            eop_block = torch.full((B,), -1, dtype=torch.long, device=device)
            generated_so_far = 0

            for block_i in range(max_blocks):
                # Cond block_mask (noise-independent; constant across block resamples)
                num_gen_cached = cur_latent_len - latent_len
                gen_valid = torch.ones(B, num_gen_cached + S, dtype=torch.bool, device=device)
                kv_col_valid = torch.cat([prefill_col_valid, gen_valid], dim=1)
                block_mask = kv_col_valid.unsqueeze(1).expand(-1, S, -1)

                # Uncond block_mask: no prefill, only generated blocks + current block
                if use_cfg:
                    cfg_block_mask = torch.ones(B, S, cfg_cur_latent_len + S, dtype=torch.bool, device=device)

                # Block-level EOP rejection: resample this block with fresh noise while
                # it is in the premature zone (would stop an active item before
                # min_gen_blocks), up to max_block_eop_retries extra attempts. infer()
                # is read-only on both KV caches; the stateful APG momentum buffer is
                # snapshotted here and restored before each retry so resamples are exact.
                premature_zone = (min_gen_blocks > 1) and ((block_i + 1) < min_gen_blocks)
                apg_snapshot = apg_buffer.running_average if apg_buffer is not None else None
                eop_idx_b = [None] * B
                for block_attempt in range(max_block_eop_retries + 1):
                    if apg_buffer is not None:
                        apg_buffer.running_average = apg_snapshot

                    # Standard Euler ODE integration: start from noise at t=0, integrate to t=1
                    xt = torch.randn(B, S, latent_dim, device=device, dtype=dtype)
                    for j in range(n_steps):
                        gen_time = step_size * j
                        t = torch.full((B, S), gen_time, dtype=dtype, device=device)

                        cond_v = self.transformer.infer(
                            x=xt, time=t, mask=None,
                            block_mask=block_mask, position=position, kv_cache=kvcache,
                        )['last_hidden_state']

                        if use_cfg and gen_time >= cfg_start_t:
                            uncond_v = self.transformer.infer(
                                x=xt, time=t, mask=None,
                                block_mask=cfg_block_mask, position=cfg_position,
                                kv_cache=cfg_kvcache,
                            )['last_hidden_state']

                            if guidance_method == "apg":
                                t_scalar = gen_time
                                pred_sample = xt + (1 - t_scalar) * cond_v
                                null_sample = xt + (1 - t_scalar) * uncond_v
                                out = apg_forward(
                                    pred_sample, null_sample, cfg_strength, apg_buffer,
                                    eta=apg_eta, norm_threshold=apg_norm_threshold,
                                    dims=[-1, -2]
                                )
                                v = (out - xt) / (1 - t_scalar)
                            else:
                                v = cond_v + (cond_v - uncond_v) * cfg_strength
                        else:
                            v = cond_v

                        xt = xt + step_size * v

                    x1 = xt

                    premature = False
                    for b in range(B):
                        if finished[b]:
                            continue
                        ei = detect_eop_wavvae(x1[b:b + 1])
                        eop_idx_b[b] = ei
                        if ei is not None and premature_zone:
                            premature = True
                    if (not premature) or (block_attempt >= max_block_eop_retries):
                        break

                output_blocks.append(x1)
                generated_so_far += S

                # Per-item EOP commit + per-item max block check (reuse eop_idx_b)
                for b in range(B):
                    if finished[b]:
                        continue
                    eop_idx = eop_idx_b[b]
                    if eop_idx is not None:
                        # decode_lens: up to EOP (exclusive), for decoding wav
                        decode_lens[b] = generated_so_far - S + eop_idx
                        # train_lens: entire block containing EOP, for loss
                        train_lens[b] = generated_so_far
                        eop_block[b] = block_i
                        finished[b] = True
                    elif (block_i + 1) >= max_gen_blocks_per_item[b].item():
                        # Truncated by max_blocks, no EOP detected
                        decode_lens[b] = generated_so_far
                        train_lens[b] = generated_so_far
                        finished[b] = True

                if finished.all():
                    break

                # Prefill cond cache with generated block
                gen_clean_time = torch.ones(B, S, dtype=dtype, device=device)
                self.transformer.prefill_cache(
                    text=None, latent_cond=x1,
                    clean_time=gen_clean_time, text_time=None,
                    block_mask=block_mask, text_pos=None, clean_pos=position,
                    kv_cache=kvcache,
                )
                position = position + S
                cur_latent_len += S

                # Prefill uncond cache with generated block
                if use_cfg:
                    self.transformer.prefill_cache(
                        text=None, latent_cond=x1,
                        clean_time=gen_clean_time, text_time=None,
                        block_mask=cfg_block_mask, text_pos=None, clean_pos=cfg_position,
                        kv_cache=cfg_kvcache,
                    )
                    cfg_position = cfg_position + S
                    cfg_cur_latent_len += S

            full_sample = torch.cat(output_blocks, dim=1)  # [B, T_gen, F]
            # Abnormal (early) EOP: an item finished via EOP (eop_block >= 0) but
            # produced fewer than min_gen_blocks generated blocks. Truncated items
            # (eop_block == -1) are never flagged. min_gen_blocks <= 1 disables it.
            early_eop = bool(((eop_block >= 0) & ((eop_block + 1) < min_gen_blocks)).any().item())
            return full_sample, decode_lens, train_lens, early_eop

        # Fallback across retries: if every attempt still trips early EOP (a stable
        # truncation that resampling cannot cure), keep each item's LONGEST attempt
        # (ranked by train_lens, the full generated extent) instead of the last one.
        best_full = None       # list of [L_b, F] per item (trimmed to train_lens)
        best_decode = None     # [B]
        best_train = None      # [B]
        for attempt in range(max_eop_retries + 1):
            full_sample, decode_lens, train_lens, early_eop = _generate_once()
            if not early_eop:
                return full_sample, decode_lens, train_lens
            if best_train is None:
                best_full = [full_sample[b, :train_lens[b]].clone()
                             for b in range(full_sample.shape[0])]
                best_decode = decode_lens.clone()
                best_train = train_lens.clone()
            else:
                for b in range(full_sample.shape[0]):
                    if train_lens[b] > best_train[b]:
                        best_full[b] = full_sample[b, :train_lens[b]].clone()
                        best_decode[b] = decode_lens[b]
                        best_train[b] = train_lens[b]
        # Reassemble per-item longest attempts into [B, Tmax, F].
        B_ = best_train.shape[0]
        Tmax = int(best_train.max().item())
        merged = full_sample.new_zeros(B_, Tmax, full_sample.shape[-1])
        for b in range(B_):
            lb = int(best_train[b].item())
            if lb > 0:
                merged[b, :lb] = best_full[b]
        return merged, best_decode, best_train
