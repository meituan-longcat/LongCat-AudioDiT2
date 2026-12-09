"""Non-autoregressive conditional flow matching and latent sampling."""

from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchdiffeq import odeint
from longcat_audiodit.core.utils import exists, lens_to_mask, apg_forward, MomentumBuffer
from einops import rearrange


class CFM(nn.Module):
    def __init__(self, hparams, transformer: nn.Module):
        super().__init__()
        self.hparams = hparams

        # transformer
        self.transformer = transformer
        dim = transformer.dim
        self.dim = dim

        # conditional flow related
        self.sigma = getattr(hparams, 'sigma', 0.0)

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.no_grad()
    def sample_latent_wavvae(
        self,
        text,
        text_len,
        duration: int | int["b"],  # prompt dur + gen dur
        *,
        steps=32,
        cfg_strength=1.0,
        seed: int | None = None,
        latent_cond = None,
        latent_cond_len = None,  # [B] per-sample prompt latent lengths
        guidance_method = "cfg",  # "cfg" or "apg"
    ):
        self.eval()

        batch, text_seq_len, device = *text.shape[:2], text.device
        if isinstance(duration, int):
            duration = torch.full((batch,), duration, device=device, dtype=torch.long)

        max_duration = duration.amax().item()

        mask = lens_to_mask(duration)

        text_mask = lens_to_mask(text_len, length=text_seq_len)

        uncond_text = torch.zeros_like(text, device=device)

        if latent_cond is not None:
            latent_len = latent_cond.shape[1]
            gen_len = max_duration - latent_len
            latent_cond = F.pad(latent_cond, (0, 0, 0, gen_len), value=0)
            empty_latent_cond = torch.zeros_like(latent_cond, device=device)
            # per-sample prompt lengths
            if latent_cond_len is None:
                latent_cond_len = torch.full((batch,), latent_len, device=device, dtype=torch.long)
        else:
            latent_len = 0
            latent_cond = torch.zeros(batch, max_duration, 64, device=device)
            empty_latent_cond = latent_cond
            if latent_cond_len is None:
                latent_cond_len = torch.zeros(batch, device=device, dtype=torch.long)

        # prompt mask: [B, max_duration, 1] — True for prompt frames per sample
        prompt_mask = lens_to_mask(latent_cond_len, length=max_duration)  # [B, max_duration]
        prompt_mask_exp = rearrange(prompt_mask, 'b t -> b t 1')  # [B, max_duration, 1]
        latent_cond.masked_fill_(prompt_mask_exp.logical_not(), 0.0)

        if guidance_method == "apg":
            buffer = MomentumBuffer(momentum=-0.3)

        # neural ode
        def fn(t, x):
            # at each step, overwrite prompt region per sample
            prompt_target = prompt_noise * (1-t) + latent_cond * t
            x = torch.where(prompt_mask_exp, prompt_target, x)

            # predict flow
            output = self.transformer(
                x=x, text=text, text_len=text_len, time=t,
                mask=mask,
                cond_mask=text_mask,
                latent_cond=latent_cond,
            )
            pred = output['last_hidden_state']

            if cfg_strength < 1e-5 or t < 0.0:
                return pred

            null_x = torch.where(prompt_mask_exp, torch.zeros_like(x), x)
            null_output = self.transformer(
                x=null_x, text=uncond_text, text_len=text_len, time=t,
                mask=mask,
                cond_mask=text_mask,
                latent_cond=empty_latent_cond,
            )
            null_pred = null_output['last_hidden_state']

            if guidance_method == "apg":
                # zero out prompt region before APG
                x_masked = torch.where(prompt_mask_exp, torch.zeros_like(x), x)
                pred_masked = torch.where(prompt_mask_exp, torch.zeros_like(pred), pred)
                null_pred_masked = torch.where(prompt_mask_exp, torch.zeros_like(null_pred), null_pred)
                pred_sample = x_masked + (1 - t) * pred_masked
                null_sample = x_masked + (1 - t) * null_pred_masked
                out = apg_forward(pred_sample, null_sample, cfg_strength, buffer, eta=0.5, norm_threshold=0.0, dims=[-1, -2])
                out = (out - x_masked) / (1 - t)
                return out
            else:
                return pred + (pred - null_pred) * cfg_strength

        # noise input
        y0 = []
        for i, dur in enumerate(duration):
            if exists(seed):
                torch.manual_seed(seed + i)
            noise = torch.randn(dur, 64, device=self.device)
            y0.append(noise)
        y0 = pad_sequence(y0, padding_value=0, batch_first=True)

        t_start = 0

        t = torch.linspace(t_start, 1, steps, device=self.device)
        prompt_noise = y0.clone() * prompt_mask_exp  # keep noise only for prompt region
        trajectory = odeint(fn, y0, t, method="euler")

        sampled = trajectory[-1]
        out = sampled
        
        return out, trajectory
