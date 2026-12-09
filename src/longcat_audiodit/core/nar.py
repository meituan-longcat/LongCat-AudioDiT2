"""NAR distillation, sampling, and DMD objectives."""

from __future__ import annotations
import torch
import torch.nn.functional as F
from einops import rearrange
from longcat_audiodit.core.utils import lens_to_mask


class NARKernels:
    def get_xt(self, x0, x1, t):
        """Interpolate between noise x0 and data x1 at time t."""
        return (1 - (1 - self.sigma) * t) * x0 + t * x1

    def get_x1_from_v(self, xt, v, t):
        """Recover x1 from xt and predicted velocity v."""
        return xt + (1 - t) * v

    def get_target_v(self, x0, x1):
        """Target velocity for flow matching."""
        return x1 - (1 - self.sigma) * x0

    def dmd_generate(
        self,
        gen_times,
        text, text_len, mask, cond_mask,
        *,
        latent_cond,
        latent_cond_len,
        enable_grad_last_step=False,
    ):
        """Multi-step DMD generation using gen_times.

        IMPORTANT: Caller must set the correct adapter via set_adapter() BEFORE
        calling this method, and must keep it set until backward() completes
        (for gradient_checkpointing compatibility).

        Args:
            gen_times: list of float, generation timesteps (e.g. [0.0, 0.25, 0.5, 0.75])
            text, text_len, mask, cond_mask: standard transformer inputs
            latent_cond: [B, T_prompt, F] prompt latent condition
            latent_cond_len: [B] prompt latent lengths
            enable_grad_last_step: whether to enable grad on the last step

        Returns:
            pred_x1: [B, max_dur, F] predicted clean data
        """
        batch = text.shape[0]
        max_dur = mask.shape[1]
        device = text.device
        dtype = text.dtype
        latent_dim = latent_cond.shape[-1]

        # pad latent_cond to max_dur
        latent_cond_padded = F.pad(
            latent_cond, (0, 0, 0, max_dur - latent_cond.shape[1]), value=0.0,
        )

        # prompt region mask: True for prompt frames
        prompt_mask = lens_to_mask(latent_cond_len, length=max_dur)
        prompt_mask_exp = rearrange(prompt_mask, 'b t -> b t 1')

        x1 = latent_cond_padded.clone()

        model = self.get_policy_group_model(self._active_role)

        for step_i, gen_time in enumerate(gen_times):
            is_last = (step_i == len(gen_times) - 1)
            x0 = torch.randn_like(x1)
            time = torch.full((batch,), gen_time, dtype=dtype, device=device)
            t = rearrange(time, 'b -> b 1 1')
            xt = self.get_xt(x0, x1, t)

            do_grad = enable_grad_last_step and is_last

            if do_grad:
                torch.clear_autocast_cache()

            with torch.set_grad_enabled(do_grad):
                output = model(
                    x=xt, text=text, text_len=text_len,
                    time=time,
                    mask=mask, cond_mask=cond_mask,
                    latent_cond=latent_cond_padded,
                )
                pred_v = output['last_hidden_state']
                pred_x1 = self.get_x1_from_v(xt, pred_v, t)

            # keep prompt region as original latent
            x1 = torch.where(prompt_mask_exp, latent_cond_padded, pred_x1)

        return x1

    @torch.no_grad()
    def sample_generator(
        self,
        text,
        text_len,
        duration: int,
        *,
        latent_cond=None,
    ):
        """Few-step DMD generation for inference.

        Args:
            text: [B, T_text, D] text condition embeddings
            text_len: [B] text lengths
            duration: int, total number of latent frames (prompt + gen)
            latent_cond: [B, T_prompt, F] prompt latent (optional)

        Returns:
            pred_x1: [B, duration, F] predicted clean latent
        """
        self.eval()
        batch, device = text.shape[0], text.device

        if latent_cond is None:
            latent_cond = torch.zeros(batch, 0, self.hparams.num_mels, device=device)

        latent_cond_len = torch.full(
            (batch,), latent_cond.shape[1], device=device, dtype=torch.long
        )

        mask = lens_to_mask(
            torch.full((batch,), duration, device=device, dtype=torch.long),
            length=duration,
        )
        cond_mask = lens_to_mask(text_len, length=text.shape[1])

        pred_x1 = self.dmd_generate(
            self.gen_times,
            text=text,
            text_len=text_len,
            mask=mask,
            cond_mask=cond_mask,
            latent_cond=latent_cond,
            latent_cond_len=latent_cond_len,
            enable_grad_last_step=False,
        )
        return pred_x1

    def _build_uncond_kwargs(self, gen_kwargs: dict) -> dict:
        """Build unconditional kwargs for CFG."""
        uncond = gen_kwargs.copy()
        uncond['text'] = torch.zeros_like(gen_kwargs['text'])
        if gen_kwargs.get('latent_cond') is not None:
            uncond['latent_cond'] = torch.zeros_like(gen_kwargs['latent_cond'])
        return uncond

    def _sample_renoise_time(self, batch, dtype, device, t_min=None, t_max=None):
        """Sample random time in [t_min, t_max]."""
        t_min = t_min if t_min is not None else self.renoise_min_time
        t_max = t_max if t_max is not None else self.renoise_max_time
        time = torch.rand((batch,), dtype=dtype, device=device)
        time = t_min + (t_max - t_min) * time
        t = rearrange(time, 'b -> b 1 1')
        return time, t

    def compute_dm_target(self, pred_x1, gen_kwargs, loss_mask_exp,
                          gen_time=None):
        """Compute DMD gradient target: (pred_x1 - grad).detach().

        Same gradient computation as compute_dm_loss, but returns the target
        instead of the loss. All computation under torch.no_grad().

        Args:
            pred_x1: [B, T, F] predicted clean data from policy
            gen_kwargs: dict with standard transformer inputs
            loss_mask_exp: [B, T, 1] bool mask for synthesis region
            gen_time: float or None, current generation time (for d_dmd)

        Returns:
            [B, T, F] tensor (detached) — the target pred_x1 should move towards
        """
        batch = pred_x1.shape[0]
        dtype, device = pred_x1.dtype, pred_x1.device
        gen_uncond_kwargs = self._build_uncond_kwargs(gen_kwargs)

        with torch.no_grad():
            prompt_mask_exp = ~loss_mask_exp

            time, t = self._sample_renoise_time(batch, dtype, device)
            x0 = torch.randn_like(pred_x1)
            xt = self.get_xt(x0, pred_x1, t)
            uncond_xt = torch.where(prompt_mask_exp, torch.zeros_like(xt), xt)

            if self.d_dmd:
                ca_t_min = max(self.renoise_min_time, gen_time) if gen_time is not None else self.renoise_min_time
                ca_time, ca_t = self._sample_renoise_time(batch, dtype, device, t_min=ca_t_min)
                ca_x0 = torch.randn_like(pred_x1)
                ca_xt = self.get_xt(ca_x0, pred_x1, ca_t)
                ca_uncond_xt = torch.where(prompt_mask_exp, torch.zeros_like(ca_xt), ca_xt)

            self.set_adapter(self.ADAPTER_FAKE)
            fake_model = self.get_teacher_group_model(self.ADAPTER_FAKE)
            fake_cond_v = fake_model(x=xt, time=time, **gen_kwargs)['last_hidden_state']

            self.set_adapter(None)
            real_model = self.get_teacher_group_model(None)
            real_cond_v = real_model(x=xt, time=time, **gen_kwargs)['last_hidden_state']

            if self.d_dmd:
                real_ca_cond_v = real_model(x=ca_xt, time=ca_time, **gen_kwargs)['last_hidden_state']
                real_ca_uncond_v = real_model(x=ca_uncond_xt, time=ca_time, **gen_uncond_kwargs)['last_hidden_state']
            elif self.real_guidance_strength > 0:
                real_ca_cond_v = real_cond_v
                real_ca_uncond_v = real_model(x=uncond_xt, time=time, **gen_uncond_kwargs)['last_hidden_state']

            grad = fake_cond_v - real_cond_v
            if self.real_guidance_strength > 0:
                grad = grad + self.real_guidance_strength * (real_ca_uncond_v - real_ca_cond_v)

        return (pred_x1 - grad).detach()

    def compute_fake_loss(self, pred_x1, gen_kwargs, loss_mask_exp, n_syn_frames):
        """Compute flow matching loss for the fake model.

        The fake model learns the velocity field of policy-generated data.

        IMPORTANT: Caller must set_adapter("fake") BEFORE calling this method,
        and keep it set until backward() completes (for gradient_checkpointing
        compatibility — recomputation needs the same adapter state as forward).

        Args:
            pred_x1: [B, T, F] policy output (detached)
            gen_kwargs: dict with standard transformer inputs
            loss_mask_exp: [B, T, 1] bool mask for loss region
            n_syn_frames: [B] number of valid synthesis frames

        Returns:
            scalar fake_loss
        """
        batch = pred_x1.shape[0]
        dtype, device = pred_x1.dtype, pred_x1.device

        # sample time
        time = torch.rand((batch,), dtype=dtype, device=device)
        t = rearrange(time, 'b -> b 1 1')

        x0 = torch.randn_like(pred_x1)
        xt = self.get_xt(x0, pred_x1, t)
        target_v = self.get_target_v(x0, pred_x1)

        fake_model = self.get_teacher_group_model(self.ADAPTER_FAKE)
        fake_out = fake_model(x=xt, time=time, **gen_kwargs)
        pred_v = fake_out['last_hidden_state']

        loss = F.mse_loss(pred_v.type_as(target_v), target_v, reduction='none')
        loss = (loss * loss_mask_exp).sum(dim=(1, 2)) / n_syn_frames
        loss = loss.mean()

        return loss
