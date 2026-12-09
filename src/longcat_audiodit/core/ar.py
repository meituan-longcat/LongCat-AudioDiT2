"""AR self-forcing, distilled sampling, and DMD objectives."""

from __future__ import annotations
import random
import torch
import torch.nn.functional as F
from einops import rearrange
from longcat_audiodit.core.bcfm_utils import detect_eop_wavvae, make_infer_block_mask_remainder
from longcat_audiodit.core.kv_cache import BCFMKVCache


class ARKernels:
    def get_xt(self, x0, x1, t):
        return (1 - (1 - self.sigma) * t) * x0 + t * x1

    def get_x1_from_v(self, xt, v, t):
        return xt + (1 - t) * v

    def get_target_v(self, x0, x1):
        return x1 - (1 - self.sigma) * x0

    def self_forcing_generate(
        self,
        text, text_len, latent_cond,
        *,
        latent_cond_len=None,
        grad_steps_per_block=None,
    ):
        """Block-AR generation with self-forcing for training.

        Gradient is enabled at one ODE step *per generation block*; the step
        index can differ across blocks (``grad_steps_per_block[block_i]``), so
        each block is denoised to a possibly different depth before its single
        grad-bearing step. The schedule is shared across the batch so the inner
        ODE-step count stays a scalar (keeps generation batchable). Between
        blocks the KV-cache is updated with detached results, so each block's
        gradient graph is independent.

        Args:
            text: [B, T_text, D] text condition embeddings
            text_len: [B] text lengths
            latent_cond: [B, T_prompt_max, F] prompt latent (right-padded) or None
            latent_cond_len: [B] actual prompt lengths (required if latent_cond is padded)
            grad_steps_per_block: list[int] | None, per-block ODE step that gets
                gradient. If None (or too short) it is randomly sampled/extended
                to length ``max_blocks``.

        Returns:
            full_sample: [B, T_gen, F] generated latent (synthesis only, excludes prompt)
            actual_lens: [B] actual synthesis lengths (without EOP frames, for reward)
            dmd_lens: [B] lengths including full EOP block (for DMD loss)
        """
        S = self.block_size
        B, device = text.shape[0], text.device
        dtype = text.dtype
        latent_dim = self.hparams.num_mels

        distill_steps = self.distill_steps
        gen_times = self.gen_times

        # prefill KV-cache with text + latent_cond
        kvcache = BCFMKVCache()
        text_seq_len = text.shape[1]
        latent_len = latent_cond.shape[1] if latent_cond is not None else 0

        # If latent_cond_len not provided, assume all items have full length
        if latent_cond_len is None:
            latent_cond_len = torch.full((B,), latent_len, dtype=torch.long, device=device)

        # Per-item max generation blocks: total - prompt_blocks_i
        prompt_blocks_per_item = (latent_cond_len + S - 1) // S  # [B]
        max_gen_blocks_per_item = self.max_blocks - prompt_blocks_per_item  # [B]
        max_blocks = max_gen_blocks_per_item.max().item()  # loop upper bound

        text_time = torch.full((B, text_seq_len), self.text_time, dtype=dtype, device=device)
        clean_time = torch.ones(B, latent_len, dtype=dtype, device=device)
        if latent_len > 0:
            prefill_mask = make_infer_block_mask_remainder(text_seq_len, latent_len, S).to(device)
        else:
            prefill_mask = torch.ones(text_seq_len, text_seq_len, dtype=torch.bool, device=device)
        prefill_mask = prefill_mask.unsqueeze(0).expand(B, -1, -1)

        # Apply sequence mask to prefill: mask out padding in text and latent_cond
        # prefill_mask shape: [B, C+N, C+N] where C=text_seq_len, N=latent_len
        # Columns corresponding to text padding or latent padding should be False
        text_valid = torch.arange(text_seq_len, device=device).unsqueeze(0) < text_len.unsqueeze(1)  # [B, C]
        latent_valid = torch.arange(latent_len, device=device).unsqueeze(0) < latent_cond_len.unsqueeze(1)  # [B, N]
        col_valid = torch.cat([text_valid, latent_valid], dim=1)  # [B, C+N]
        col_valid = col_valid.unsqueeze(1)  # [B, 1, C+N]
        prefill_mask = prefill_mask & col_valid

        # Per-item positions: text_pos is shared (text has its own position space),
        # clean_pos is per-item [B, latent_len] so that each item's prompt positions
        # are consecutive 0..latent_cond_len[i]-1 (padding positions are arbitrary, masked out).
        text_pos = torch.arange(text_seq_len, device=device).unsqueeze(0).expand(B, -1)  # [B, C]
        clean_pos = torch.arange(latent_len, device=device).unsqueeze(0).expand(B, -1)  # [B, N]

        policy_model = self.get_policy_group_model(self.ADAPTER_POLICY)
        policy_model.prefill_cache(
            text=text, latent_cond=latent_cond,
            clean_time=clean_time, text_time=text_time,
            block_mask=prefill_mask, text_pos=text_pos, clean_pos=clean_pos,
            kv_cache=kvcache,
        )

        output_blocks = []
        # Per-item generation position: starts from each item's actual prompt length
        # so that prompt and generation positions are consecutive.
        # position shape: [B, S]
        position = latent_cond_len.unsqueeze(1) + torch.arange(S, device=device).unsqueeze(0)  # [B, S]
        cur_latent_len = latent_len

        # Pre-compute KV-cache column validity mask for text+latent prefill portion
        # Shape: [B, text_seq_len + latent_len]
        prefill_col_valid = torch.cat([text_valid, latent_valid], dim=1)  # [B, text_seq_len + latent_len]

        # Per-item tracking
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        actual_lens = torch.zeros(B, dtype=torch.long, device=device)   # without EOP, for reward
        dmd_lens = torch.zeros(B, dtype=torch.long, device=device)      # with full EOP block, for DMD loss
        generated_so_far = 0

        # Per-block gradient-step schedule. Shared across the batch so the inner
        # ODE-step count stays scalar (keeps generation batchable). Each block
        # places its single grad-bearing step at grad_steps_per_block[block_i],
        # i.e. it is denoised to a possibly different depth per block.
        if grad_steps_per_block is None:
            grad_steps_per_block = [random.randint(0, distill_steps - 1)
                                    for _ in range(max_blocks)]
        elif len(grad_steps_per_block) < max_blocks:
            grad_steps_per_block = list(grad_steps_per_block) + [
                random.randint(0, distill_steps - 1)
                for _ in range(max_blocks - len(grad_steps_per_block))
            ]

        for block_i in range(max_blocks):
            # x1 is the current prediction of clean data for this block
            x1 = torch.randn(B, S, latent_dim, device=device, dtype=dtype)
            # block_mask: [B, S, kv_len]. kv_len = prefill + generated_blocks + current_block
            num_gen_cached = cur_latent_len - latent_len  # how many generated frames in cache
            kv_len = text_seq_len + latent_len + num_gen_cached + S
            # All generated positions are valid; prefill positions use prefill_col_valid
            gen_valid = torch.ones(B, num_gen_cached + S, dtype=torch.bool, device=device)
            kv_col_valid = torch.cat([prefill_col_valid, gen_valid], dim=1)  # [B, kv_len]
            block_mask = kv_col_valid.unsqueeze(1).expand(-1, S, -1)  # [B, S, kv_len]

            gsi_b = grad_steps_per_block[block_i]
            for j in range(gsi_b + 1):
                gen_time = gen_times[j]
                x0 = torch.randn_like(x1)
                t = torch.full((B, S), gen_time, dtype=dtype, device=device)
                t_expand = rearrange(t, 'b s -> b s 1')
                xt = self.get_xt(x0, x1, t_expand)

                if j == gsi_b:
                    # Gradient checkpointing on the (only) grad-bearing infer() call to
                    # cut the K retained generation graphs' activation footprint.
                    # We must freeze a read-only snapshot of the KV cache: the live
                    # `kvcache` keeps growing (prefill_cache appends generated blocks
                    # after this point), so recompute during backward would otherwise
                    # read a longer context than the forward did and mismatch block_mask.
                    # The snapshot is a shallow dict-copy; entries point at the same
                    # immutable cache tensors (prefill rebinds dict keys to new tensors
                    # rather than mutating in place), so this is cheap and correct.
                    frozen_kv = BCFMKVCache()
                    frozen_kv.k_cache = dict(kvcache.k_cache)
                    frozen_kv.v_cache = dict(kvcache.v_cache)
                    v = policy_model.infer(
                        x=xt, time=t, mask=None,
                        block_mask=block_mask, position=position, kv_cache=frozen_kv,
                        grad_checkpoint=True,
                    )['last_hidden_state']
                    pred_x1 = self.get_x1_from_v(xt, v, t_expand)
                    x1 = pred_x1
                else:
                    with torch.no_grad():
                        v = policy_model.infer(
                            x=xt, time=t, mask=None,
                            block_mask=block_mask, position=position, kv_cache=kvcache,
                        )['last_hidden_state']
                        pred_x1 = self.get_x1_from_v(xt, v, t_expand)
                        x1 = pred_x1

            output_blocks.append(x1)
            generated_so_far += S

            # Per-item EOP detection + per-item max block check
            with torch.no_grad():
                for b in range(B):
                    if finished[b]:
                        continue
                    eop_idx = detect_eop_wavvae(x1[b:b + 1].detach())
                    if eop_idx is not None:
                        actual_lens[b] = generated_so_far - S + eop_idx  # without EOP frame, for reward
                        dmd_lens[b] = generated_so_far  # include full EOP block, for DMD loss
                        finished[b] = True
                    elif (block_i + 1) >= max_gen_blocks_per_item[b].item():
                        actual_lens[b] = generated_so_far
                        dmd_lens[b] = generated_so_far
                        finished[b] = True

            # Stop if all items finished
            if finished.all():
                break

            # prefill cache with generated block (detached)
            with torch.no_grad():
                gen_clean_time = torch.ones(B, S, dtype=dtype, device=device)
                # Mask: same as block_mask (current block attends to all valid KV positions)
                gen_prefill_mask = block_mask  # [B, S, kv_len] — already has padding masked
                policy_model.prefill_cache(
                    text=None, latent_cond=x1.detach(),
                    clean_time=gen_clean_time, text_time=None,
                    block_mask=gen_prefill_mask, text_pos=None, clean_pos=position,  # [B, S]
                    kv_cache=kvcache,
                )
            position = position + S  # [B, S] each item advances by S
            cur_latent_len += S

        full_sample = torch.cat(output_blocks, dim=1)  # [B, num_gen_blocks * S, F]
        return full_sample, actual_lens, dmd_lens

    @torch.no_grad()
    def sample_generator(
        self,
        text, text_len,
        *,
        latent_cond=None,
        latent_cond_len=None,
        steps=None,
        min_gen_blocks=2,
        max_eop_retries=3,
        max_block_eop_retries=0,
    ):
        """Block-AR generation for inference (no grad, with EOP detection).

        Uses policy adapter. Returns generated latent (synthesis only).

        Anti abnormal-EOP guard (two layers, both gated by ``min_gen_blocks > 1``):

        1. Block-level resampling (``max_block_eop_retries > 0``, preferred): while a
           block is still in the premature zone (would stop an active item before
           ``min_gen_blocks`` generated blocks), the block alone is resampled with
           fresh noise until no active item emits an EOP, up to
           ``max_block_eop_retries`` extra attempts. This keeps the already-generated
           prefix intact instead of throwing the whole sequence away. It is exact
           because ``infer`` is read-only on the KV cache (``update=False``); the
           block is only committed via ``prefill_cache`` after acceptance.
        2. Whole-sequence re-inference (``max_eop_retries``, fallback): if a block
           still trips a premature EOP after its resamples, the attempt is flagged
           and the whole generation re-run with fresh noise, keeping each item's
           longest attempt once retries are exhausted.

        ``min_gen_blocks <= 1`` disables both (default -> behaviour unchanged).

        Args:
            text: [B, T_text, D]
            text_len: [B]
            latent_cond: [B, T_prompt_max, F] (optional, right-padded)
            latent_cond_len: [B] actual prompt lengths (optional)
            steps: int, number of ODE steps per block (default: distill_steps)

        Returns:
            full_sample: [B, T_gen, F] generated latent (synthesis only)
            actual_lens: [B] actual synthesis lengths
        """
        self.eval()
        S = self.block_size
        B, device = text.shape[0], text.device
        dtype = text.dtype
        latent_dim = self.hparams.num_mels

        n_steps = steps if steps is not None else self.distill_steps
        step_size = 1.0 / n_steps
        gen_times_infer = [step_size * i for i in range(n_steps + 1)]

        min_gen_blocks = int(min_gen_blocks or 0)
        max_eop_retries = int(max_eop_retries)
        max_block_eop_retries = int(max_block_eop_retries)

        # ---- noise-independent setup (computed once, reused across retries) ----
        text_seq_len = text.shape[1]
        latent_len = latent_cond.shape[1] if latent_cond is not None else 0

        if latent_cond_len is None:
            latent_cond_len = torch.full((B,), latent_len, dtype=torch.long, device=device)

        # Per-item max generation blocks: total - prompt_blocks_i
        prompt_blocks_per_item = (latent_cond_len + S - 1) // S  # [B]
        max_gen_blocks_per_item = self.max_blocks - prompt_blocks_per_item  # [B]
        max_blocks = max_gen_blocks_per_item.max().item()  # loop upper bound

        text_time = torch.full((B, text_seq_len), self.text_time, dtype=dtype, device=device)
        clean_time = torch.ones(B, latent_len, dtype=dtype, device=device)
        if latent_len > 0:
            prefill_mask = make_infer_block_mask_remainder(text_seq_len, latent_len, S).to(device)
        else:
            prefill_mask = torch.ones(text_seq_len, text_seq_len, dtype=torch.bool, device=device)
        prefill_mask = prefill_mask.unsqueeze(0).expand(B, -1, -1)

        # Mask out padding in prefill
        text_valid = torch.arange(text_seq_len, device=device).unsqueeze(0) < text_len.unsqueeze(1)
        latent_valid = torch.arange(latent_len, device=device).unsqueeze(0) < latent_cond_len.unsqueeze(1)
        col_valid = torch.cat([text_valid, latent_valid], dim=1).unsqueeze(1)
        prefill_mask = prefill_mask & col_valid

        # Per-item positions for RoPE continuity
        text_pos = torch.arange(text_seq_len, device=device).unsqueeze(0).expand(B, -1)  # [B, C]
        clean_pos = torch.arange(latent_len, device=device).unsqueeze(0).expand(B, -1)  # [B, N]

        policy_model = self.get_policy_group_model(self.ADAPTER_POLICY)

        # Pre-compute KV-cache column validity for prefill portion
        prefill_col_valid = torch.cat([text_valid, latent_valid], dim=1)  # [B, text_seq_len + latent_len]

        def _generate_once():
            # Fresh KV-cache + prefill for this attempt (generation noise below is
            # what makes a re-run differ from the previous one).
            kvcache = BCFMKVCache()
            policy_model.prefill_cache(
                text=text, latent_cond=latent_cond,
                clean_time=clean_time, text_time=text_time,
                block_mask=prefill_mask, text_pos=text_pos, clean_pos=clean_pos,
                kv_cache=kvcache,
            )

            output_blocks = []
            # Per-item generation position: starts from each item's actual prompt length
            position = latent_cond_len.unsqueeze(1) + torch.arange(S, device=device).unsqueeze(0)  # [B, S]
            cur_latent_len = latent_len

            finished = torch.zeros(B, dtype=torch.bool, device=device)
            actual_lens = torch.zeros(B, dtype=torch.long, device=device)
            # Generated block index at which each item emitted EOP (-1 => never / truncated)
            eop_block = torch.full((B,), -1, dtype=torch.long, device=device)
            generated_so_far = 0

            for block_i in range(max_blocks):
                # Build block_mask with padding masked (noise-independent; constant
                # across block-level resample attempts since the cache is untouched)
                num_gen_cached = cur_latent_len - latent_len
                gen_valid = torch.ones(B, num_gen_cached + S, dtype=torch.bool, device=device)
                kv_col_valid = torch.cat([prefill_col_valid, gen_valid], dim=1)
                block_mask = kv_col_valid.unsqueeze(1).expand(-1, S, -1)

                # Block-level EOP rejection: while this block is in the premature
                # zone (would stop an active item before min_gen_blocks), resample
                # the whole block with fresh noise until no active item emits an EOP,
                # up to max_block_eop_retries extra attempts. infer() is read-only on
                # the KV cache (update=False), so re-running the block before the
                # prefill_cache commit below leaves the cache byte-identical.
                premature_zone = (min_gen_blocks > 1) and ((block_i + 1) < min_gen_blocks)
                eop_idx_b = [None] * B
                for block_attempt in range(max_block_eop_retries + 1):
                    x1 = torch.randn(B, S, latent_dim, device=device, dtype=dtype)
                    for j in range(n_steps):
                        gen_time = gen_times_infer[j]
                        x0 = torch.randn_like(x1)
                        t = torch.full((B, S), gen_time, dtype=dtype, device=device)
                        t_expand = rearrange(t, 'b s -> b s 1')
                        xt = self.get_xt(x0, x1, t_expand)

                        v = policy_model.infer(
                            x=xt, time=t, mask=None,
                            block_mask=block_mask, position=position, kv_cache=kvcache,
                        )['last_hidden_state']
                        x1 = self.get_x1_from_v(xt, v, t_expand)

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
                        actual_lens[b] = generated_so_far - S + eop_idx
                        eop_block[b] = block_i
                        finished[b] = True
                    elif (block_i + 1) >= max_gen_blocks_per_item[b].item():
                        actual_lens[b] = generated_so_far
                        finished[b] = True

                if finished.all():
                    break

                # prefill cache
                gen_clean_time = torch.ones(B, S, dtype=dtype, device=device)
                policy_model.prefill_cache(
                    text=None, latent_cond=x1,
                    clean_time=gen_clean_time, text_time=None,
                    block_mask=block_mask, text_pos=None, clean_pos=position,  # [B, S]
                    kv_cache=kvcache,
                )
                position = position + S  # [B, S] each item advances by S
                cur_latent_len += S

            full_sample = torch.cat(output_blocks, dim=1)
            # Abnormal (early) EOP: an item finished via EOP (eop_block >= 0) but
            # produced fewer than min_gen_blocks generated blocks. Truncated items
            # (eop_block == -1) are never flagged. min_gen_blocks <= 1 disables it.
            early_eop = bool(((eop_block >= 0) & ((eop_block + 1) < min_gen_blocks)).any().item())
            return full_sample, actual_lens, early_eop

        # Fallback across retries: if every attempt still trips early EOP (a stable
        # truncation that resampling cannot cure), keep each item's LONGEST attempt
        # instead of the last one. best_full stores per-item trimmed latents so the
        # granularity is correct for B > 1 as well.
        best_full = None       # list of [L_b, F] per item
        best_lens = None       # [B]
        for attempt in range(max_eop_retries + 1):
            full_sample, actual_lens, early_eop = _generate_once()
            if not early_eop:
                return full_sample, actual_lens
            if best_lens is None:
                best_full = [full_sample[b, :actual_lens[b]].clone()
                             for b in range(full_sample.shape[0])]
                best_lens = actual_lens.clone()
            else:
                for b in range(full_sample.shape[0]):
                    if actual_lens[b] > best_lens[b]:
                        best_full[b] = full_sample[b, :actual_lens[b]].clone()
                        best_lens[b] = actual_lens[b]
        # Reassemble per-item longest attempts into [B, Tmax, F].
        B_ = best_lens.shape[0]
        Tmax = int(best_lens.max().item())
        merged = full_sample.new_zeros(B_, Tmax, full_sample.shape[-1])
        for b in range(B_):
            lb = int(best_lens[b].item())
            if lb > 0:
                merged[b, :lb] = best_full[b]
        return merged, best_lens

    def _build_uncond_kwargs(self, gen_kwargs, loss_mask_exp):
        """Zero text and prompt values while keeping positions and synthesis context."""
        uncond = gen_kwargs.copy()
        uncond["text"] = torch.zeros_like(gen_kwargs["text"])
        latent_cond = gen_kwargs.get("latent_cond")
        if latent_cond is not None:
            uncond["latent_cond"] = torch.where(loss_mask_exp, latent_cond, torch.zeros_like(latent_cond))
        return uncond

    def _sample_renoise_time(self, batch, seq_len, dtype, device, t_min=None, t_max=None):
        """Sample random time and expand for BlockDiT.

        Returns:
            time: [B, T] per-frame time for BlockDiT.forward()
            t: [B, 1, 1] for broadcasting with [B, T, F] tensors
        """
        t_min = t_min if t_min is not None else self.renoise_min_time
        t_max = t_max if t_max is not None else self.renoise_max_time
        time_scalar = torch.rand((batch,), dtype=dtype, device=device)
        time_scalar = t_min + (t_max - t_min) * time_scalar
        t = rearrange(time_scalar, 'b -> b 1 1')
        time = time_scalar.unsqueeze(1).expand(-1, seq_len)  # [B, T]
        return time, t

    def compute_fake_loss(self, pred_x1, gen_kwargs, loss_mask_exp, n_syn_frames):
        """Flow matching loss on full sequence using fake model (non-AR).

        IMPORTANT: Caller must set_adapter("fake") BEFORE calling this method.

        Args:
            pred_x1: [B, T, F] policy output (detached)
            gen_kwargs: dict with keys for BlockDiT.forward()
                Note: gen_kwargs should NOT contain 'time' — it is built here.
            loss_mask_exp: [B, T, 1] bool mask for loss region
            n_syn_frames: [B] number of valid synthesis elements

        Returns:
            scalar fake_loss
        """
        batch = pred_x1.shape[0]
        seq_len = pred_x1.shape[1]
        dtype, device = pred_x1.dtype, pred_x1.device

        # BlockDiT.forward() expects time with shape [B, T_noisy] (per-frame)
        # Use uniform time per sample, expanded to all frames
        time_scalar = torch.rand((batch,), dtype=dtype, device=device)
        t = rearrange(time_scalar, 'b -> b 1 1')
        time = time_scalar.unsqueeze(1).expand(-1, seq_len)  # [B, T_noisy]

        x0 = torch.randn_like(pred_x1)
        xt = self.get_xt(x0, pred_x1, t)
        target_v = self.get_target_v(x0, pred_x1)

        fake_model = self.get_teacher_group_model(self.ADAPTER_FAKE)
        fake_out = fake_model(x=xt, time=time, **gen_kwargs)
        pred_v = fake_out['last_hidden_state']

        loss = F.mse_loss(pred_v.type_as(target_v), target_v, reduction='none')
        loss = (loss * loss_mask_exp).sum(dim=(1, 2)) / n_syn_frames
        return loss.mean()

    def compute_dm_target(self, pred_x1, gen_kwargs, loss_mask_exp, gen_time=None):
        """Compute DMD gradient target on full sequence (non-AR).

        All computation under torch.no_grad().

        Both branches use the full sequence. The unconditional branch zeros
        text and prompt values and shares synthesis noise, timesteps, and positions.

        Args:
            pred_x1: [B, T, F] predicted clean data (prompt + gen, tight concat)
            gen_kwargs: dict with standard BlockDiT inputs (should NOT contain 'time')
            loss_mask_exp: [B, T, 1] bool mask for synthesis region
            gen_time: float | [B, T] tensor | None (for d_dmd). A [B, T] tensor
                gives a per-frame ca-branch renoise lower bound (per-block grad
                schedule); a float applies one bound to all frames.

        Returns:
            [B, T, F] tensor (detached)
        """
        batch = pred_x1.shape[0]
        seq_len = pred_x1.shape[1]
        dtype, device = pred_x1.dtype, pred_x1.device

        with torch.no_grad():
            # Cond: noise full sequence (prompt + gen)
            time, t = self._sample_renoise_time(batch, seq_len, dtype, device)
            x0 = torch.randn_like(pred_x1)
            xt = self.get_xt(x0, pred_x1, t)

            if self.d_dmd:
                # ca branch renoise lower bound. gen_time may be:
                #   * [B, T] per-frame tensor (per-block schedule) -> per-frame t_min
                #   * float / None -> single scalar t_min
                if torch.is_tensor(gen_time):
                    ca_t_min_bt = torch.clamp(gen_time, min=self.renoise_min_time)
                    ca_time = ca_t_min_bt + (self.renoise_max_time - ca_t_min_bt) * torch.rand_like(ca_t_min_bt)
                else:
                    ca_t_min = max(self.renoise_min_time, gen_time) if gen_time is not None else self.renoise_min_time
                    ca_time, _ = self._sample_renoise_time(batch, seq_len, dtype, device, t_min=ca_t_min)
                ca_t = ca_time.unsqueeze(-1)  # [B, T, 1]
                ca_x0 = torch.randn_like(pred_x1)
                ca_xt = self.get_xt(ca_x0, pred_x1, ca_t)

            gen_uncond_kwargs = self._build_uncond_kwargs(gen_kwargs, loss_mask_exp)

            self.set_adapter(self.ADAPTER_FAKE)
            fake_model = self.get_teacher_group_model(self.ADAPTER_FAKE)
            fake_cond_v = fake_model(x=xt, time=time, **gen_kwargs)['last_hidden_state']

            # real cond velocity (full seq)
            self.set_adapter(None)
            real_model = self.get_teacher_group_model(None)
            real_cond_v = real_model(x=xt, time=time, **gen_kwargs)['last_hidden_state']

            # CFG correction
            if self.d_dmd:
                real_ca_cond_v = real_model(x=ca_xt, time=ca_time, **gen_kwargs)['last_hidden_state']
                ca_uncond_xt = torch.where(loss_mask_exp, ca_xt, torch.zeros_like(ca_xt))
                real_ca_uncond_v = real_model(
                    x=ca_uncond_xt, time=ca_time, **gen_uncond_kwargs
                )['last_hidden_state']
            elif self.real_guidance_strength > 0:
                real_ca_cond_v = real_cond_v
                uncond_xt = torch.where(loss_mask_exp, xt, torch.zeros_like(xt))
                real_ca_uncond_v = real_model(
                    x=uncond_xt, time=time, **gen_uncond_kwargs
                )['last_hidden_state']

            grad = fake_cond_v - real_cond_v
            if self.real_guidance_strength > 0:
                cfg_correction = (real_ca_uncond_v - real_ca_cond_v) * loss_mask_exp
                grad = grad + self.real_guidance_strength * cfg_correction

        return (pred_x1 - grad).detach()
