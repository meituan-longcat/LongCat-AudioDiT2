"""Custom audio scoring and candidate-group normalization for NFT and DMDR."""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from math import isfinite
from typing import Protocol

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RewardBatch:
    """Candidate-major audio and metadata, aligned by row."""

    waveforms: torch.Tensor
    lengths: torch.Tensor
    sample_rate: int
    texts: tuple[str, ...]
    target_seconds: tuple[float, ...]
    prompt_waveforms: torch.Tensor | None = None
    prompt_lengths: torch.Tensor | None = None
    prompt_texts: tuple[str, ...] | None = None


class RewardScorer(Protocol):
    """Return one finite score per candidate, with higher scores preferred."""

    def __call__(self, batch: RewardBatch) -> torch.Tensor | Sequence[float]: ...


@dataclass(frozen=True)
class _RewardSpec:
    name: str
    weight: float
    factory: str
    kwargs: dict

    def build(self, device):
        module, _, attribute = self.factory.partition(":")
        factory = getattr(import_module(module), attribute)
        scorer = factory(device=device, **self.kwargs)
        if not callable(scorer):
            raise TypeError(f"Reward {self.name!r} factory must return a callable")
        return scorer


def reward_specs(settings):
    if not isinstance(settings, dict) or not settings:
        raise ValueError("NFT and DMDR require at least one custom scorer in the 'reward' config")
    specs = []
    for name, config in settings.items():
        if (
            not isinstance(name, str) or not name or name == "group_std"
            or not isinstance(config, dict) or config.keys() - {"factory", "weight", "kwargs"}
        ):
            raise ValueError(
                f"Invalid reward entry {name!r}. Expected factory, weight, and optional kwargs"
            )
        factory = config.get("factory")
        if not isinstance(factory, str):
            raise ValueError(f"Reward {name!r} requires a factory written as 'module:function'")
        module, separator, attribute = factory.partition(":")
        if (
            not separator or not attribute.isidentifier()
            or not all(part.isidentifier() for part in module.split("."))
        ):
            raise ValueError(f"Reward {name!r} requires a factory written as 'module:function'")
        weight = config.get("weight")
        if type(weight) not in (int, float) or not isfinite(weight) or weight < 0:
            raise ValueError(f"Reward {name!r} weight must be a finite nonnegative number")
        kwargs = config.get("kwargs", {})
        if not isinstance(kwargs, dict) or "device" in kwargs:
            raise ValueError(
                f"Reward {name!r} kwargs must be an object. The framework supplies device"
            )
        if weight:
            specs.append(_RewardSpec(name, weight, factory, kwargs))
    if not specs or not isfinite(sum(spec.weight for spec in specs)):
        raise ValueError("Custom reward weights must have a finite positive sum")
    return specs


class AudioAdvantages:
    """Decode candidates, aggregate their scores, and normalize within prompt groups."""

    def __init__(self, model, specs, *, global_std=False, candidates_per_batch=1,
                 min_decode_frames=None):
        self.model = model
        self.scorers = [(spec, spec.build(model.device)) for spec in specs]
        self.global_std = global_std
        self.candidates_per_batch = candidates_per_batch
        self.min_decode_frames = min_decode_frames
        self.last_metrics = {}

    def _decode_batch(self, batch, samples, lengths):
        prompt, prompt_text, text, target_seconds = batch.reward_data
        h = self.model.config.hparams
        hop = h["latent_hop"] * h["hop_size"]
        count = len(samples)
        width = max(candidate.shape[1] for candidate in samples)
        sample = samples[0] if count == 1 else torch.cat([
            F.pad(candidate, (0, 0, 0, width - candidate.shape[1])) for candidate in samples
        ])
        length = torch.cat(lengths)
        longest_speech = int(length.max())
        decode_width = width if longest_speech else 0
        if self.min_decode_frames is not None:
            # Preserve the BCFM NFT decode window and report only speech before EOP.
            decode_width = min(width, max(longest_speech, self.min_decode_frames))
        if decode_width:
            waveform = self.model.vae.decode(sample[:, :decode_width].float().transpose(1, 2))[:, 0]
        else:
            waveform = sample.new_zeros((sample.shape[0], 0))
        reference = reference_lengths = reference_texts = None
        if prompt is not None:
            reference = prompt.reshape(len(text), -1).repeat(count, 1)
            if prompt_text is not None:
                reference_texts = tuple(prompt_text) * count
            reference_lengths = (
                torch.full_like(length, reference.shape[-1]) if batch.prompt_wav_lengths is None
                else batch.prompt_wav_lengths.repeat(count)
            )
        return RewardBatch(
            waveforms=waveform,
            lengths=length * hop,
            sample_rate=h["sampling_rate"],
            texts=tuple(text) * count,
            target_seconds=tuple(target_seconds) * count,
            prompt_waveforms=reference,
            prompt_lengths=reference_lengths,
            prompt_texts=reference_texts,
        )

    @torch.no_grad()
    def __call__(self, batch, samples, lengths):
        rows = []
        metric_rows = {spec.name: [] for spec, _ in self.scorers}
        size = self.candidates_per_batch
        for start in range(0, len(samples), size):
            end = start + size
            audio = self._decode_batch(batch, samples[start:end], lengths[start:end])
            combined = audio.waveforms.new_zeros(len(audio.texts), dtype=torch.float64)
            for spec, scorer in self.scorers:
                scores = torch.as_tensor(
                    scorer(audio), device=combined.device, dtype=combined.dtype,
                )
                if scores.shape != combined.shape or not torch.isfinite(scores).all():
                    raise ValueError(
                        f"Reward {spec.name!r} must return {len(audio.texts)} finite scores"
                    )
                combined += spec.weight * scores
                metric_rows[spec.name].append(scores)
            rows.append(combined)
        rewards = torch.cat(rows).reshape(len(samples), batch.text.shape[0]).transpose(0, 1)
        if not torch.isfinite(rewards).all():
            raise ValueError("Combined reward scores must be finite")
        self.last_metrics = {
            "reward": float(rewards.mean()),
            "reward_group_std": float(rewards.std(dim=1, correction=0).mean()),
            **{
                f"reward_{name}": float(torch.cat(values).mean())
                for name, values in metric_rows.items()
            },
        }
        means = rewards.mean(dim=1, keepdim=True)
        std = (
            rewards.std(correction=0) if self.global_std
            else rewards.std(dim=1, keepdim=True, correction=0)
        )
        return ((rewards - means) / (std + 1e-4)).to(device=batch.text.device, dtype=torch.float32)
