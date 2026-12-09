"""Prompt preparation and waveform synthesis shared by the Python and CLI APIs."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F


def normalize_text(text):
    return re.sub(r"\s+", " ", re.sub(r'["“”‘’]', " ", text.lower()))


def _duration_counts(text):
    chars = re.sub(r"\s+", "", text)
    chinese = sum("\u4e00" <= c <= "\u9fff" for c in chars)
    letters = sum(c.isalpha() and not "\u4e00" <= c <= "\u9fff" for c in chars)
    return chinese, letters, len(chars) - chinese - letters


def estimate_seconds(text):
    chinese, letters, other = _duration_counts(text)
    if chinese > letters:
        chinese += other
    else:
        letters += other
    return chinese * .21 + letters * .082


def truncate_text_to_duration(text, limit):
    estimated = estimate_seconds(text)
    chinese, letters, _ = _duration_counts(text)
    end = len(text)
    while end and estimated > limit:
        end -= 1
        char = text[end]
        if char.isspace():
            continue
        is_chinese = "\u4e00" <= char <= "\u9fff"
        estimated -= .21 if is_chinese or (not char.isalpha() and chinese > letters) else .082
    return text[:end], max(0., estimated)


def load_waveform(path, sample_rate, max_seconds=None):
    import soundfile as sf

    with sf.SoundFile(path) as source:
        sr = source.samplerate
        frames = -1
        if max_seconds is not None and max_seconds < len(source) / sr:
            frames = max(1, int(max_seconds * sr))
        audio = source.read(frames=frames, dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.mean(axis=1))
    if sr != sample_rate:
        from torchaudio.functional import resample
        audio = resample(audio, sr, sample_rate)
    return audio


@dataclass
class SynthesisOutput:
    waveform: torch.Tensor
    sample_rate: int
    latent: torch.Tensor


@torch.no_grad()
def encode_text(model, tokenizer, prompts):
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
    out = model.text_encoder(**inputs, output_hidden_states=True)
    text = out.last_hidden_state
    text = F.layer_norm(text, (text.shape[-1],), eps=1e-6)
    embedding = out.hidden_states[0]
    embedding = F.layer_norm(embedding, (embedding.shape[-1],), eps=1e-6)
    return (text + embedding).float(), inputs.attention_mask.sum(dim=1)


@torch.no_grad()
def prepare(model, tokenizer, text, prompt_audio, prompt_text, *, training=False,
            target_seconds=None, prompt_seconds=None):
    if not text.strip():
        raise ValueError("Text must contain at least one non-whitespace character")
    if (prompt_audio is None) != (prompt_text is None):
        raise ValueError("Supply both prompt_audio and prompt_text for voice cloning")
    h = model.config.hparams
    sr, hop = h["sampling_rate"], h["hop_size"] * h["latent_hop"]
    normalize = str.lower if training else normalize_text
    text = normalize(text)
    prompt_text = normalize(prompt_text or "")
    if prompt_audio is None:
        conditioning = text
        prompt = torch.empty(1, 0, h["num_mels"], device=model.device)
        waveform = None
    else:
        separator = " " if training or (prompt_text and prompt_text[-1] in ",.?!") else ""
        conditioning = prompt_text + separator + text
        waveform = (load_waveform(prompt_audio, sr, prompt_seconds)
                    if isinstance(prompt_audio, (str, Path)) else prompt_audio)
        if waveform.ndim != 1 or not waveform.numel() or not torch.isfinite(waveform).all():
            raise ValueError("Prompt audio must be a nonempty finite mono waveform")
        waveform = waveform.to(device=model.device, dtype=torch.float32)
        if not training:
            waveform = (waveform * (10 ** (-6 / 20) / (waveform.abs().max() + 1e-8))).clamp(-1, 1)
        offset = 0 if training else 3
        padded = F.pad(waveform, (0, (-waveform.numel()) % hop + offset * hop))
        latent = model.vae.encode(padded[None, None])
        prompt = (latent[..., :-offset] if offset else latent).transpose(1, 2)
        if training:
            waveform = padded
    embedding, lengths = encode_text(model, tokenizer, [conditioning])
    prompt_frames = prompt.shape[1]
    seconds = prompt_frames * hop / sr
    max_duration = h.get("max_wav_duration", 60)
    if seconds >= max_duration:
        raise ValueError("Prompt exhausts the model's duration limit")
    duration = target_seconds
    if duration is None:
        duration = min(estimate_seconds(text), max_duration - seconds)
        if not training or model.config.architecture == "nar":
            estimate = estimate_seconds(prompt_text)
            if estimate > 0:
                duration *= min(1.5, max(1., seconds / estimate))
    return embedding, lengths, prompt, waveform, duration, text, prompt_text


@torch.no_grad()
def synthesize(model, tokenizer, text, *, prompt_audio=None, prompt_text=None, seed=1024):
    if not model.config.synthesis:
        raise ValueError("This checkpoint lacks the text encoder and WavVAE")
    h = model.config.hparams
    sr, hop = h["sampling_rate"], h["hop_size"] * h["latent_hop"]
    ar = model.config.architecture == "ar"
    distilled = model.config.family == "dmd"
    devices = [model.device.index] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        if devices:
            with torch.cuda.device(model.device):
                torch.cuda.manual_seed(seed)
        embedding, lengths, prompt, _, duration, _, _ = prepare(
            model, tokenizer, text, prompt_audio, prompt_text
        )
        prompt_frames = prompt.shape[1]
        kwargs = dict(latent_cond=prompt)
        if ar:
            block = h["dit_block_size"]
            max_blocks = model.generator.max_blocks - math.ceil(prompt_frames / block)
            if max_blocks < 1:
                raise ValueError("Prompt exhausts the AR block budget")
            min_blocks = min(max(2, int(.9 * math.ceil(duration * sr / hop / block))), max(1, max_blocks - 1))
            kwargs.update(min_gen_blocks=min_blocks, max_eop_retries=3 if distilled else 10,
                          max_block_eop_retries=3 if distilled else 20)
        else:
            maximum = int(h.get("max_wav_duration", 60) * sr / hop)
            kwargs["duration"] = min(maximum, max(1, int(duration * sr / hop)) + prompt_frames)
            if kwargs["duration"] <= prompt_frames:
                raise ValueError("No synthesis frames remain after the prompt")
        if not distilled:
            kwargs.update(steps=16, cfg_strength=4.0, guidance_method="apg")
            if ar:
                kwargs["cfg_start_t"] = .2
        retry_with_shorter_prompt = ar and distilled and prompt_frames > 1
        if retry_with_shorter_prompt:
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(model.device) if devices else None
        result = model.sample(embedding, lengths, **kwargs)
        if retry_with_shorter_prompt:
            actual_frames = int(result.actual_lens[0])
            # EOP in the first frame of the minimum block is already accepted
            # by the sampler. Also retry empty output when the minimum is one block.
            min_frames = max(1, (min_blocks - 1) * block)
            if actual_frames < min_frames:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, model.device)
                kwargs["latent_cond"] = prompt[:, :-1]
                retry = model.sample(embedding, lengths, **kwargs)
                if int(retry.actual_lens[0]) > actual_frames:
                    result = retry
        latent = result.latent[:, :int(result.actual_lens[0])] if ar else result.latent[:, prompt_frames:]
        if latent.shape[1] == 0:
            raise RuntimeError("The model ended generation before producing speech")
        waveform = model.vae.decode(latent.float().transpose(1, 2))[0, 0]
    return SynthesisOutput(waveform, sr, latent)
