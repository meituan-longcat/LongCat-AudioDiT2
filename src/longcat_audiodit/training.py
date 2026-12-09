"""Explicit DMD phases with independent optimizer ownership and resumable state.

Inputs are frozen text embeddings and prompt latents. Encoding, reward scoring
and data storage belong to the caller. No optimizer-private fields are touched.
"""
from __future__ import annotations

import random
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import chain

import torch
import torch.nn.functional as F

from .core.bcfm_utils import make_block_mask_remainder
from .core.utils import lens_to_mask
from .objectives import nft_loss


@dataclass
class Batch:
    text: torch.Tensor
    text_len: torch.Tensor
    prompt: torch.Tensor
    prompt_len: torch.Tensor
    duration: int | None = None
    reward_data: object = None
    sequence_lengths: torch.Tensor | None = None
    prompt_wav_lengths: torch.Tensor | None = None

    def repeat_conditioning(self, count):
        return replace(self, **{
            name: repeat_rows(getattr(self, name), count)
            for name in ("text", "text_len", "prompt", "prompt_len")
        })

    def validate(self, architecture, latent_dim):
        b = self.text.shape[0]
        if self.text.ndim != 3 or self.prompt.ndim != 3 or self.prompt.shape[0] != b:
            raise ValueError("text and prompt must be [batch, length, channels]")
        if self.prompt.shape[-1] != latent_dim:
            raise ValueError("Prompt latent dimension mismatch")
        for name, value, maximum in (("text", self.text_len, self.text.shape[1]),
                                      ("prompt", self.prompt_len, self.prompt.shape[1])):
            if value.shape != (b,) or value.dtype != torch.long:
                raise ValueError(f"{name} lengths must be int64 [batch]")
            if (value < 0).any() or (value > maximum).any():
                raise ValueError(f"Invalid {name} length")
        if (self.text_len == 0).any():
            raise ValueError("At least one text token is required")
        if architecture == "nar" and (self.duration is None
                                      or self.duration <= int(self.prompt_len.max())
                                      or self.duration < self.prompt.shape[1]):
            raise ValueError("NAR duration must exceed every prompt length")
        if self.sequence_lengths is not None:
            lengths = self.sequence_lengths
            if (architecture != "nar" or lengths.shape != (b,) or lengths.dtype != torch.long
                    or (lengths <= self.prompt_len).any() or (lengths > self.duration).any()):
                raise ValueError("Invalid NAR sequence lengths")
        tensors = [self.text, self.text_len, self.prompt, self.prompt_len,
                   self.sequence_lengths, self.prompt_wav_lengths]
        if any(t.device != self.text.device for t in tensors if t is not None):
            raise ValueError("Batch tensors must share one device")


@dataclass(frozen=True)
class TrainConfig:
    policy_lr: float = 1e-4
    fake_lr: float = 1e-4
    policy_warmup_steps: int = 0
    betas: tuple[float, float] = (.9, .95)
    weight_decay: float = .01
    max_grad_norm: float = 1.
    samples: int = 1
    prompts_per_step: int = 1
    truncate_oversized_text: bool = False
    sample_candidates_per_batch: int = 1
    train_candidates_per_batch: int | None = None
    reward_candidates_per_batch: int = 1
    precision: str = "fp32"
    gradient_checkpointing: bool | None = None
    old_sync_interval: int = 0
    old_decay: float = 0.
    ema_decay: float | None = None
    ema_interval: int = 1
    dmd_weight: float = 1.
    nft_weight: float = 0.
    rollout_steps: int = 16
    old_decay_type: int | None = None
    nft_start_step: int = 0
    nft_timesteps: int = 1
    nft_beta: float = 1.
    advantage_clip: float = 5.
    reference_weight: float = 0.

    def __post_init__(self):
        object.__setattr__(self, "betas", tuple(self.betas))
        if len(self.betas) != 2 or any(not 0 <= value < 1 for value in self.betas):
            raise ValueError("AdamW betas must contain two values in [0, 1)")
        if self.samples < 1 or self.prompts_per_step < 1 or self.policy_warmup_steps < 0 or self.policy_lr <= 0 or self.fake_lr <= 0:
            raise ValueError("samples and learning rates must be positive")
        for size in (self.sample_candidates_per_batch, self.train_candidates_per_batch,
                     self.reward_candidates_per_batch):
            if size is not None and (size <= 0 or self.samples % size):
                raise ValueError("Candidate minibatch sizes must divide samples")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("precision must be fp32 or bf16")
        if self.old_sync_interval < 0 or not 0 <= self.old_decay <= 1:
            raise ValueError("Invalid old-policy synchronization settings")
        if self.ema_interval < 1 or (self.ema_decay is not None and not 0 <= self.ema_decay < 1):
            raise ValueError("EMA decay must lie in [0, 1)")
        if self.dmd_weight <= 0 or self.rollout_steps < 1 or self.old_decay_type not in {None, 0, 1, 2}:
            raise ValueError("Invalid DMD weight, NFT rollout steps or old decay schedule")
        if self.nft_weight < 0 or self.nft_start_step < 0 or self.nft_timesteps < 1:
            raise ValueError("Invalid NFT schedule")
        if self.nft_beta <= 0 or self.advantage_clip <= 0 or self.reference_weight < 0:
            raise ValueError("Invalid NFT objective settings")


def masked_mse(sample, target, mask):
    denominator = mask.sum(dim=(1, 2)).clamp(min=1) * sample.shape[-1]
    loss = F.mse_loss(sample, target.detach(), reduction="none")
    return ((loss * mask).sum(dim=(1, 2)) / denominator).mean()


def repeat_rows(value, count):
    if isinstance(value, torch.Tensor):
        return value.repeat((count,) + (1,) * (value.ndim - 1))
    return value


def forward_kwargs(batch, mask, latent, h, ar=False):
    cond_mask = lens_to_mask(batch.text_len, length=batch.text.shape[1])
    # BlockDiT teacher forcing always aligns text, clean and noisy tokens.
    result = dict(text=batch.text, text_len=batch.text_len, mask=mask, cond_mask=cond_mask,
                  latent_cond=latent)
    if ar:
        b, seq_len = mask.shape
        text_len = batch.text.shape[1]
        block_mask = make_block_mask_remainder(text_len, seq_len, h.dit_block_size).to(mask.device)
        block_mask = block_mask.unsqueeze(0).expand(b, -1, -1)
        full_mask = torch.cat([cond_mask, mask, mask], dim=-1).unsqueeze(1)
        result.update(
            clean_time=torch.ones(b, seq_len, dtype=batch.text.dtype, device=mask.device),
            text_time=torch.full((b, text_len), -1., dtype=batch.text.dtype, device=mask.device),
            block_mask=block_mask.logical_and(full_mask),
        )
    return result


class _RoleLoss(torch.nn.Module):
    """Expose one optimizer's parameters and its completed loss graph to DDP."""

    def __init__(self, parameters):
        super().__init__()
        self.weights = torch.nn.ParameterList(parameters)

    def forward(self, loss):
        return loss


class Trainer:
    """Independent optimizer phases with FP32 master weights and optional DDP."""
    def __init__(self, model, config=TrainConfig()):
        if model.config.inference_only or model.generator.adapters is None:
            raise ValueError("Training requires a LoRA model configured for NFT, DMD or DMDR")
        self.mode = model.config.training_mode or ("dmdr" if config.nft_weight else "dmd")
        if model.config.training_mode == "dmd" and config.nft_weight:
            raise ValueError("Use the dmdr mode for a joint objective")
        if model.config.training_mode == "dmdr" and not config.nft_weight:
            raise ValueError("DMDR requires a positive nft_weight")
        self.model, self.config = model, config
        self.g = model.generator
        if config.gradient_checkpointing is not None:
            self.g.transformer.gradient_checkpointing = config.gradient_checkpointing
        step_count = config.rollout_steps if self.mode == "nft" else self.g.distill_steps
        if self.mode != "dmd" and config.nft_timesteps > step_count:
            raise ValueError("NFT timesteps cannot exceed its rollout schedule")
        self.step_index = 0
        self._in_step = False
        self._failed = False
        self.parameters = {r: self.g.adapters.parameters(r) for r in self.g.adapters.names if r != "old"}
        if any(p.dtype != torch.float32 for ps in self.parameters.values() for p in ps):
            raise ValueError("Keep training parameters FP32; use precision=bf16 for autocast")
        if {id(p) for p in self.parameters["policy"]} & {id(p) for p in self.parameters.get("fake", ())}:
            raise ValueError("Optimizer parameter ownership overlaps")
        self.optimizers = {
            role: torch.optim.AdamW(params, lr=getattr(config, role + "_lr"),
                                    betas=config.betas,
                                    weight_decay=config.weight_decay if role == "policy" else 0.,
                                    foreach=False)
            for role, params in self.parameters.items()
        }
        self._parallel_updates = {}
        self.ema = ({name: p.detach().clone() for name, p in self.g.adapters.named_parameters("policy")}
                    if config.ema_decay is not None else None)

    def enable_data_parallel(self):
        from torch.nn.parallel import DistributedDataParallel

        if self._parallel_updates:
            raise RuntimeError("Data parallel is already configured")
        device = self.model.device
        # DMD interleaves fake optimizer updates with live policy graphs. DDP
        # wraps each role's loss separately so their reducer lifetimes never overlap.
        try:
            for role, parameters in self.parameters.items():
                self.g.adapters.train_only(role)
                self._parallel_updates[role] = DistributedDataParallel(
                    _RoleLoss(parameters),
                    device_ids=[device.index] if device.type == "cuda" else None,
                    broadcast_buffers=False,
                    find_unused_parameters=True,
                    gradient_as_bucket_view=True,
                )
        finally:
            self.g.adapters.train_only()

    def autocast(self):
        if self.config.precision == "fp32":
            return nullcontext()
        return torch.autocast(self.model.device.type, dtype=torch.bfloat16)

    def update(self, role, loss):
        _, norm = self._update_from_losses(role, iter((loss,)), 1)
        return norm

    def _update_from_losses(self, role, losses, count):
        optimizer = self.optimizers[role]
        if role == "policy" and self.config.policy_warmup_steps:
            progress = min(1., self.step_index / self.config.policy_warmup_steps)
            optimizer.param_groups[0]["lr"] = 1e-5 + (self.config.policy_lr - 1e-5) * progress ** 2
        optimizer.zero_grad(set_to_none=True)
        self.g.set_adapter(role)
        self.g.adapters.train_only(role)
        parallel = self._parallel_updates.get(role)
        total = torch.zeros((), device=self.model.device)
        for index in range(count):
            # Backpropagate each term so only one policy graph stays in memory.
            # The final backward reduces the accumulated gradient across ranks.
            sync = parallel.no_sync() if parallel is not None and index + 1 < count else nullcontext()
            with sync:
                loss = next(losses)
                if not torch.isfinite(loss.detach()):
                    raise FloatingPointError(f"Nonfinite {role} loss")
                (parallel(loss) if parallel is not None else loss).backward()
            total = total + loss.detach()
        params = self.parameters[role]
        norm = torch.nn.utils.clip_grad_norm_(
            params, self.config.max_grad_norm if self.config.max_grad_norm > 0 else float("inf"),
            error_if_nonfinite=True, foreach=False,
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return total, float(norm)

    def _nar(self, batch, times):
        g, h = self.g, self.g.hparams
        b, duration = batch.text.shape[0], batch.duration
        if batch.sequence_lengths is None:
            mask = torch.ones(b, duration, dtype=torch.bool, device=batch.text.device)
        else:
            mask = lens_to_mask(batch.sequence_lengths, length=duration)
        prompt_mask = lens_to_mask(batch.prompt_len, length=duration)
        loss_mask = (mask & ~prompt_mask).unsqueeze(-1)
        prompt = F.pad(batch.prompt, (0, 0, 0, duration - batch.prompt.shape[1]))
        kwargs = forward_kwargs(batch, mask, prompt, h)
        with self.autocast():
            sample = g.dmd_generate(
                times, batch.text, batch.text_len, mask, kwargs["cond_mask"],
                latent_cond=batch.prompt, latent_cond_len=batch.prompt_len,
                enable_grad_last_step=True,
            )
        denominator = loss_mask.sum(dim=(1, 2)).clamp(min=1) * sample.shape[-1]
        return sample, sample.detach(), loss_mask, denominator, kwargs, {"gen_time": times[-1]}, None, None

    def _ar(self, batch, schedule):
        g, h = self.g, self.g.hparams
        with self.autocast():
            sample, actual_lens, lengths = g.self_forcing_generate(
                batch.text, batch.text_len, batch.prompt,
                latent_cond_len=batch.prompt_len, grad_steps_per_block=schedule,
            )
        return self._pack_ar(batch, sample, actual_lens, lengths, schedule)

    def _pack_ar(self, batch, sample, actual_lens, lengths, schedule=None):
        g, h = self.g, self.g.hparams
        b, _, channels = sample.shape
        full_lens = batch.prompt_len + lengths
        full_length = int(full_lens.max())
        full = sample.new_zeros(b, full_length, channels)
        loss_mask = torch.zeros(b, full_length, 1, dtype=torch.bool, device=sample.device)
        for i in range(b):
            p, n = int(batch.prompt_len[i]), int(lengths[i])
            full[i, :p] = batch.prompt[i, :p]
            full[i, p:p+n] = sample[i, :n].detach()
            loss_mask[i, p:p+n] = True
        kwargs = forward_kwargs(batch, lens_to_mask(full_lens, length=full_length), full, h, ar=True)
        denominator = loss_mask.sum(dim=(1, 2)).clamp(min=1) * channels
        gen_time = None
        if schedule is not None and g.d_dmd:
            gen_time = torch.full((b, full_length), g.renoise_min_time,
                                  device=sample.device, dtype=batch.text.dtype)
            syn_times = torch.tensor([g.gen_times[j] for j in schedule], device=sample.device,
                                     dtype=batch.text.dtype).repeat_interleave(g.block_size)
            for i in range(b):
                p, n = int(batch.prompt_len[i]), int(lengths[i])
                gen_time[i, p:p+n] = syn_times[:n]
        target_args = {"gen_time": gen_time}
        return sample, full, loss_mask, denominator, kwargs, target_args, lengths, actual_lens

    def nft_active(self):
        return self.mode == "nft" or (
            self.mode == "dmdr" and self.step_index >= self.config.nft_start_step
        )

    @torch.no_grad()
    def _rollout(self, batch):
        g, h = self.g, self.g.hparams
        kwargs = dict(latent_cond=batch.prompt, latent_cond_len=batch.prompt_len,
                      steps=self.config.rollout_steps, cfg_strength=4., guidance_method="apg")
        with self.autocast():
            if self.model.config.architecture == "ar":
                sample, actual, lengths = g.sample_generator_cfg(
                    batch.text, batch.text_len, max_eop_retries=0, **kwargs
                )
                return sample, actual, lengths
            sample, _ = g.sample_latent_wavvae(batch.text, batch.text_len, batch.duration, **kwargs)
        mask = torch.ones(sample.shape[:2], dtype=torch.bool, device=sample.device)
        loss_mask = (mask & ~lens_to_mask(batch.prompt_len, length=batch.duration)).unsqueeze(-1)
        condition = F.pad(batch.prompt, (0, 0, 0, batch.duration - batch.prompt.shape[1]))
        return (sample, sample, loss_mask, None, forward_kwargs(batch, mask, condition, h),
                None, None, None)

    def step(self, batch, *, advantage_fn=None):
        if self._failed:
            raise RuntimeError("A previous step failed; restore a committed checkpoint before continuing")
        if self._in_step:
            raise RuntimeError("Trainer step is not reentrant")
        batch.validate(self.model.config.architecture, self.g.hparams.num_mels)
        if self.nft_active() and advantage_fn is None:
            raise ValueError("Active NFT requires advantage_fn(batch, samples, lengths) returning [B, K]")
        self._in_step = True
        try:
            if self.mode == "nft":
                metrics = self._nft_step(batch, advantage_fn)
            else:
                metrics = self._step(batch, advantage_fn)
        except BaseException:
            self._failed = True
            raise
        finally:
            self._in_step = False
            self.g.adapters.train_only()
            self.g.set_adapter("policy")
        return metrics

    def _nft_minibatch_size(self):
        if self.model.config.architecture == "ar":
            return (self.config.train_candidates_per_batch or 1) if self.mode == "nft" else 1
        return self.config.train_candidates_per_batch or self.config.samples

    def _ar_nft_rollouts(self, batch):
        count = self.config.sample_candidates_per_batch
        repeated = batch.repeat_conditioning(count)
        records = []
        for _ in range(self.config.samples // count):
            sample, actual, lengths = self._rollout(repeated)
            # Keep the EOP block and zero any blocks sampled after it.
            sample.masked_fill_(~lens_to_mask(lengths, length=sample.shape[1]).unsqueeze(-1), 0)
            size = batch.text.shape[0]
            records.extend(zip(sample.split(size), actual.split(size), lengths.split(size)))
        return records

    def _ar_nft_minibatches(self, batch, records, advantages):
        size = self._nft_minibatch_size()
        repeated = batch.repeat_conditioning(size)
        for start in range(0, len(records), size):
            samples, actual, lengths = zip(*records[start:start + size])
            width = max(sample.shape[1] for sample in samples)
            sample = torch.cat([F.pad(item, (0, 0, 0, width - item.shape[1])) for item in samples])
            _, clean, mask, _, kwargs, _, _, _ = self._pack_ar(
                repeated, sample, torch.cat(actual), torch.cat(lengths)
            )
            advantage = advantages[:, start:start + size].transpose(0, 1).reshape(-1)
            yield clean, mask, kwargs, advantage

    def _nft_losses(self, batch, records, advantage_fn):
        g, config = self.g, self.config
        ar = self.model.config.architecture == "ar"
        grouped_ar = ar and self.mode == "nft"
        with torch.no_grad():
            samples, lengths = [], []
            for record in records:
                sample = record[0].detach()
                if self.model.config.architecture == "nar":
                    lengths_or_max = batch.duration if batch.sequence_lengths is None else batch.sequence_lengths
                    actual = lengths_or_max - batch.prompt_len
                    synthesis = sample.new_zeros(sample.shape[0], int(actual.max()), sample.shape[-1])
                    for i in range(sample.shape[0]):
                        start, length = int(batch.prompt_len[i]), int(actual[i])
                        synthesis[i, :length] = sample[i, start:start + length]
                    sample = synthesis
                else:
                    # Reward lengths exclude EOP; training lengths include its block.
                    actual = record[1] if grouped_ar else record[7]
                samples.append(sample)
                lengths.append(actual)
            advantages = advantage_fn(batch, samples, lengths)
            if advantages.shape != (batch.text.shape[0], config.samples) or not torch.isfinite(advantages).all():
                raise ValueError("Advantages must be finite [batch, samples]")
            advantages = advantages.detach().to(batch.text.device)
        step_count = config.rollout_steps if self.mode == "nft" else g.distill_steps
        n_minibatches = config.samples // self._nft_minibatch_size()
        if grouped_ar:
            minibatches = self._ar_nft_minibatches(batch, records, advantages)
        elif not ar:
            # NAR candidates in a minibatch share a noise timestep and sequence shape.
            size = self._nft_minibatch_size()
            minibatches = []
            for start in range(0, len(records), size):
                group = records[start:start + size]
                clean = torch.cat([record[1].detach() for record in group])
                mask = torch.cat([record[2] for record in group])
                kwargs = {name: repeat_rows(value, size) for name, value in group[0][4].items()}
                advantage = advantages[:, start:start + size].transpose(0, 1).reshape(-1)
                minibatches.append((clean, mask, kwargs, advantage))
        else:
            minibatches = [(record[1].detach(), record[2], record[4], advantages[:, k])
                           for k, record in enumerate(records)]
        for clean, mask, kwargs, advantage in minibatches:
            times = torch.randperm(step_count, device=clean.device)[:config.nft_timesteps].float() / step_count
            for scalar in times:
                if ar:
                    scalar = scalar.item()
                    t = torch.full((clean.shape[0], 1, 1), scalar, dtype=clean.dtype, device=clean.device)
                    model_time = torch.full(clean.shape[:2], scalar, dtype=clean.dtype, device=clean.device)
                else:
                    model_time = scalar.expand(clean.shape[0])
                    t = model_time[:, None, None]
                xt = (1 - t) * torch.randn_like(clean) + t * clean
                with self.autocast():
                    with torch.no_grad():
                        g.set_adapter("old")
                        old = g.transformer(x=xt, time=model_time, **kwargs)["last_hidden_state"]
                        reference = None
                        if config.reference_weight:
                            g.set_adapter(None)
                            reference = g.transformer(x=xt, time=model_time, **kwargs)["last_hidden_state"]
                    g.set_adapter("policy")
                    prediction = g.transformer(x=xt, time=model_time, **kwargs)["last_hidden_state"]
                    value = nft_loss(prediction, old, reference, xt, clean, t, advantage, mask,
                                     beta=config.nft_beta, advantage_clip=config.advantage_clip,
                                     reference_weight=config.reference_weight)
                yield value / (n_minibatches * config.nft_timesteps)

    def _nft_step(self, batch, advantage_fn):
        self.g.set_adapter("old")
        if self.model.config.architecture == "ar":
            records = self._ar_nft_rollouts(batch)
        else:
            records = [self._rollout(batch) for _ in range(self.config.samples)]
        self.model.train()
        self.g.adapters.train_only("policy")
        minibatches = self.config.samples // self._nft_minibatch_size()
        count = minibatches * self.config.nft_timesteps
        loss, norm = self._update_from_losses("policy", self._nft_losses(batch, records, advantage_fn), count)
        self._finish_step(batch, True)
        return dict(step=self.step_index, policy_loss=float(loss.detach()),
                    nft_loss=float(loss.detach()), policy_grad_norm=norm)

    def _nar_dmdr_step(self, batch, advantage_fn):
        """Sample candidates and update the fake adapter once per group."""
        g, config = self.g, self.config
        size = config.sample_candidates_per_batch
        groups = config.samples // size
        num_rows = batch.text.shape[0]
        repeated = replace(batch, **{name: repeat_rows(getattr(batch, name), size) for name in
                           ("text", "text_len", "prompt", "prompt_len", "sequence_lengths")})
        index = random.randint(0, g.distill_steps - 1)
        schedule = g.gen_times[:index + 1]
        active = self.nft_active()
        if active and self.step_index == config.nft_start_step:
            g.adapters.sync("old", "policy")

        records = []
        dmd_values, fake_losses, fake_norms, nft_values = [], [], [], []

        def losses():
            for _ in range(groups):
                g.adapters.train_only("policy")
                g.set_adapter("policy")
                sample, clean, mask, denominator, kwargs, target_args, _, _ = self._nar(repeated, schedule)
                g.set_adapter("fake")
                g.adapters.train_only("fake")
                with self.autocast():
                    fake = g.compute_fake_loss(clean, kwargs, mask, denominator)
                fake_norms.append(self.update("fake", fake))
                fake_losses.append(float(fake.detach()))
                with torch.no_grad(), self.autocast():
                    target = g.compute_dm_target(clean, kwargs, mask, **target_args)
                if active:
                    shared = {k: v[:num_rows] if isinstance(v, torch.Tensor) else v
                              for k, v in kwargs.items()}
                    for candidate in clean.split(num_rows):
                        records.append((candidate, candidate, mask[:num_rows], None, shared, None, None, None))
                g.adapters.train_only("policy")
                g.set_adapter("policy")
                with self.autocast():
                    dmd = masked_mse(sample, target, mask) / groups
                dmd_values.append(dmd.detach())
                yield config.dmd_weight * dmd
            if active:
                for value in self._nft_losses(batch, records, advantage_fn):
                    nft_values.append(value.detach())
                    yield config.nft_weight * value

        count = groups
        if active:
            count += config.samples // self._nft_minibatch_size() * config.nft_timesteps
        total, norm = self._update_from_losses("policy", losses(), count)
        self._finish_step(batch, active)
        return dict(step=self.step_index, policy_loss=float(total), dmd_loss=float(sum(dmd_values)),
                    nft_loss=float(sum(nft_values)), fake_loss=sum(fake_losses) / groups,
                    policy_grad_norm=norm, fake_grad_norm=sum(fake_norms) / groups)

    def _step(self, batch, advantage_fn):
        self.model.train()
        ar = self.model.config.architecture == "ar"
        g = self.g
        if not ar and self.mode == "dmdr" and self.config.sample_candidates_per_batch > 1:
            return self._nar_dmdr_step(batch, advantage_fn)
        if ar:
            schedule = [random.randint(0, g.distill_steps - 1) for _ in range(g.max_blocks)]
        else:
            # Sample a stopping timestep and keep the schedule through that step.
            index = random.randint(0, g.distill_steps - 1)
            schedule = g.gen_times[:index + 1]
        records, fake_losses, fake_norms = [], [], []
        # AR samples all candidates before fake updates. NAR interleaves them.
        if ar:
            for _ in range(self.config.samples):
                g.adapters.train_only("policy")
                g.set_adapter("policy")
                records.append(self._ar(batch, schedule))
        targets = []
        for k in range(self.config.samples):
            if not ar:
                g.adapters.train_only("policy")
                g.set_adapter("policy")
                records.append(self._nar(batch, schedule))
            sample, full, mask, denominator, kwargs, target_args, lengths, _ = records[k]
            g.set_adapter("fake")
            g.adapters.train_only("fake")
            with self.autocast():
                fake_loss = g.compute_fake_loss(full.detach(), kwargs, mask, denominator)
            fake_norms.append(self.update("fake", fake_loss))
            fake_losses.append(float(fake_loss.detach()))
            with torch.no_grad(), self.autocast():
                target = g.compute_dm_target(full.detach(), kwargs, mask, **target_args)
            if ar:
                synthesis = torch.zeros_like(sample.detach())
                for i in range(sample.shape[0]):
                    p, n = int(batch.prompt_len[i]), int(lengths[i])
                    synthesis[i, :n] = target[i, p:p+n]
                target = synthesis
                mask = lens_to_mask(lengths, length=sample.shape[1]).unsqueeze(-1)
            targets.append((target, mask))
        g.set_adapter("policy")
        g.adapters.train_only("policy")
        loss = torch.tensor(0., device=batch.text.device)
        with self.autocast():
            for record, (target, mask) in zip(records, targets):
                loss = loss + masked_mse(record[0], target, mask)
            loss = loss / self.config.samples
        dmd_value = float(loss.detach())
        nft_value = 0.
        active = self.nft_active()
        loss = self.config.dmd_weight * loss
        if active:
            if self.step_index == self.config.nft_start_step:
                self.g.adapters.sync("old", "policy")
            auxiliary = self._nft_losses(batch, records, advantage_fn)
            losses = chain((loss,), (self.config.nft_weight * term for term in auxiliary))
            minibatches = self.config.samples // self._nft_minibatch_size()
            total, norm = self._update_from_losses(
                "policy", losses, 1 + minibatches * self.config.nft_timesteps,
            )
            nft_value = (float(total) - float(loss.detach())) / self.config.nft_weight
            loss = total
        else:
            norm = self.update("policy", loss)
        self._finish_step(batch, active)
        return dict(step=self.step_index, policy_loss=float(loss.detach()),
                    dmd_loss=dmd_value, nft_loss=nft_value,
                    fake_loss=sum(fake_losses) / len(fake_losses), policy_grad_norm=norm,
                    fake_grad_norm=sum(fake_norms) / len(fake_norms))

    @torch.no_grad()
    def _finish_step(self, batch, nft_active):
        settings = self.config
        if self.ema is not None and (self.step_index + 1) % settings.ema_interval == 0:
            decay = min((1 + self.step_index) / (10 + self.step_index), settings.ema_decay)
            for name, p in self.g.adapters.named_parameters("policy"):
                average = self.ema[name]
                average.add_((1 - decay) * (p - average))
        relative = self.step_index - (settings.nft_start_step if self.mode == "dmdr" else 0)
        if nft_active and settings.old_sync_interval and relative % settings.old_sync_interval == 0:
            decay = settings.old_decay
            if settings.old_decay_type is not None:
                flat, rate, limit = ((0, 0., 0.), (0, .001, .5), (75, .0075, .999))[settings.old_decay_type]
                decay = min(max(0, relative - flat) * rate, limit)
            self.g.adapters.sync("old", "policy", decay)
        self.step_index += 1


DMDTrainer = Trainer
