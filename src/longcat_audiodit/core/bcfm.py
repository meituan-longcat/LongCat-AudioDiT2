"""Block-conditional flow matching and latent sampling."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchdiffeq import odeint
from longcat_audiodit.core.utils import exists, apg_forward, MomentumBuffer
from longcat_audiodit.core.bcfm_utils import make_infer_block_mask_remainder, detect_eop_wavvae
from einops import rearrange
from longcat_audiodit.core.kv_cache import BCFMKVCache


class BCFM(nn.Module):
    def __init__(self, hparams, transformer: nn.Module):
        super().__init__()
        self.hparams = hparams

        # transformer
        self.transformer = transformer
        dim = transformer.dim
        self.dim = dim

        # conditional flow related
        self.sigma = getattr(hparams, 'sigma', 0.0)

        # bcfm
        self.block_size = hparams.dit_block_size
        self.text_time = -1

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.no_grad()
    def sample_latent_wavvae(
        self,
        text,
        text_len,
        duration: int | int["b"],  # noqa: F821
        *,
        steps=32,
        cfg_strength=1.0,
        seed: int | None = None,
        latent_cond = None,
        guidance_method="cfg",
        apg_momentum=-0.3,
        apg_eta=0.5,
        apg_norm_threshold=0.0,
    ):
        self.eval()
        batch, text_seq_len, device, dtype = *text.shape[:2], text.device, text.dtype
        if isinstance(duration, int):
            duration = torch.full((batch,), duration, device=device, dtype=torch.long)

        S = self.block_size

        max_duration = duration.amax()

        if latent_cond is not None:
            latent_len = latent_cond.shape[1]
            empty_latent_cond = None
            empty_latent_len = 0
        else:
            latent_cond = None
            empty_latent_cond = None
            empty_latent_len = 0
            latent_len = 0

        # kv cache
        kvcache = BCFMKVCache()
        cfg_kvcache = BCFMKVCache()

        # APG buffer (only used when guidance_method == "apg")
        if guidance_method == "apg":
            apg_buffer = MomentumBuffer(momentum=apg_momentum)

        # neural ode
        def fn(t, x):
            tin = t.reshape(1, 1).expand(-1, S)
            output = self.transformer.infer(
                x=x, time=tin,
                mask=None,
                block_mask=block_mask,
                position=position,
                kv_cache=kvcache
            )
            pred = output['last_hidden_state']

            if cfg_strength < 1e-5 or t < 0.2:
                return pred

            null_output = self.transformer.infer(
                x=x, time=tin,
                mask=None,
                block_mask=empty_block_mask,
                position=empty_position,
                kv_cache=cfg_kvcache,
            )
            null_pred = null_output['last_hidden_state']

            if guidance_method == "apg":
                pred_sample = x + (1 - t) * pred
                null_sample = x + (1 - t) * null_pred
                out = apg_forward(
                    pred_sample, null_sample, cfg_strength, apg_buffer,
                    eta=apg_eta, norm_threshold=apg_norm_threshold, dims=[-1, -2]
                )
                return (out - x) / (1 - t)
            else:
                return pred + (pred - null_pred) * cfg_strength

        gen_block_num = (max_duration + S - 1) // S

        # prefill
        text_time = torch.full((batch, text_seq_len), self.text_time, dtype=dtype, device=device)
        clean_time = torch.ones(batch, latent_len, dtype=dtype, device=device)
        empty_clean_time = torch.ones(batch, empty_latent_len, dtype=dtype, device=device)
        if latent_len != 0:
            prefill_mask = make_infer_block_mask_remainder(text_seq_len, latent_len, S).to(device)
        else:
            prefill_mask = torch.ones(text_seq_len, text_seq_len, dtype=torch.bool, device=device)
        if empty_latent_len != 0:
            empty_prefill_mask = make_infer_block_mask_remainder(text_seq_len, empty_latent_len, S).to(device)
        else:
            empty_prefill_mask = torch.ones(text_seq_len, text_seq_len, dtype=torch.bool, device=device)

        prefill_mask = rearrange(prefill_mask, 't1 t2 -> 1 t1 t2').expand(batch, -1, -1)
        empty_prefill_mask = rearrange(empty_prefill_mask, 't1 t2 -> 1 t1 t2').expand(batch, -1, -1)

        text_pos = torch.arange(text_seq_len, device=device)
        clean_pos = torch.arange(latent_len, device=device)
        empty_clean_pos = torch.arange(empty_latent_len, device=device)

        self.transformer.prefill_cache(
            text=text,
            latent_cond=latent_cond,
            clean_time=clean_time,
            text_time=text_time,
            block_mask=prefill_mask,
            text_pos=text_pos,
            clean_pos=clean_pos,
            kv_cache=kvcache,
        )
        position = torch.arange(latent_len, latent_len + S, device=device)
        empty_position = torch.arange(empty_latent_len, empty_latent_len + S, device=device)
        block_count = 0
        out = latent_cond
        cur_latent_len = latent_len
        cur_empty_latent_len = empty_latent_len
        while True:
            block_mask = torch.ones(batch, S, text_seq_len + cur_latent_len + S, dtype=torch.bool, device=device)
            empty_block_mask = torch.ones(batch, S, cur_empty_latent_len + S, dtype=torch.bool, device=device)
            # noise input
            y0 = []
            for dur in duration:
                if exists(seed):
                    torch.manual_seed(seed)
                noise = torch.randn(S, 64, device=self.device)
                y0.append(noise)
            y0 = pad_sequence(y0, padding_value=0, batch_first=True)

            t_start = 0

            t = torch.linspace(t_start, 1, steps, device=self.device)
            trajectory = odeint(fn, y0, t, method="euler")
            sampled = trajectory[-1]
            block_count += 1

            # stop
            eop_idx = detect_eop_wavvae(sampled)
            if eop_idx is not None:
                sampled = sampled[:, :eop_idx]
            stop_flag = eop_idx is not None or block_count > 60
            if stop_flag and block_count == 1:
                block_count -= 1
                continue

            latent_cond = sampled
            if out is not None:
                out = torch.cat([out, sampled], dim=1)
            else:
                out = sampled

            if stop_flag:
                break

            # update states
            empty_latent_cond = sampled
            clean_time = torch.ones(batch, latent_cond.shape[1], dtype=dtype, device=device)
            empty_clean_time = torch.ones(batch, latent_cond.shape[1], dtype=dtype, device=device)
            prefill_mask = torch.ones(latent_cond.shape[1], text_seq_len + out.shape[1], dtype=torch.bool, device=device)
            prefill_mask = rearrange(prefill_mask, 't1 t2 -> 1 t1 t2').expand(batch, -1, -1)
            empty_prefill_mask = torch.ones(latent_cond.shape[1], out.shape[1] - latent_len, dtype=torch.bool, device=device)
            empty_prefill_mask = rearrange(empty_prefill_mask, 't1 t2 -> 1 t1 t2').expand(batch, -1, -1)
            clean_pos = position
            empty_clean_pos = empty_position
            position = position + S
            empty_position = empty_position + S
            cur_latent_len += sampled.shape[1]
            cur_empty_latent_len += sampled.shape[1]
            # prefill new block
            self.transformer.prefill_cache(
                text=None,
                latent_cond=latent_cond,
                clean_time=clean_time,
                text_time=None,
                block_mask=prefill_mask,
                clean_pos=clean_pos,
                text_pos=None,
                kv_cache=kvcache,
            )

            self.transformer.prefill_cache(
                text=None,
                latent_cond=empty_latent_cond,
                clean_time=empty_clean_time,
                text_time=None,
                block_mask=empty_prefill_mask,
                clean_pos=empty_clean_pos,
                text_pos=None,
                kv_cache=cfg_kvcache,
            )
        return out, trajectory
