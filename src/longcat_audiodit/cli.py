"""Command-line entry points for inference, training, and model export."""
from __future__ import annotations

import argparse
import json
import os
import random
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from . import LongCatAudioDiT, checkpoint
from .training import Batch, DMDTrainer, TrainConfig


class _TrainingRun:
    """Process placement, per-run sampling and checkpoint ownership."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.state = None
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            from accelerate import PartialState

            if self.device.type not in {"cpu", "cuda"} or self.device.index is not None:
                raise ValueError("Use --device cuda or --device cpu with torchrun")
            local_size = int(os.environ["LOCAL_WORLD_SIZE"])
            if self.device.type == "cuda" and local_size > torch.cuda.device_count():
                raise ValueError("torchrun requires one visible CUDA device per local process")
            self.state = PartialState(cpu=self.device.type == "cpu")
            if self.device.type == "cuda":
                self.device = self.state.device
        self.rank = self.state.process_index if self.state is not None else 0
        self.size = self.state.num_processes if self.state is not None else 1

    @staticmethod
    def seed(seed):
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)

    def indices(self, trainer, dataset_size=None, *, items_per_step=1):
        if dataset_size == 0:
            raise ValueError("Empty training dataset")
        if dataset_size is not None and dataset_size < self.size * items_per_step:
            raise ValueError("Training dataset needs enough items for one global step")
        if self.state is not None:
            trainer.enable_data_parallel()
        self.seed(self.args.seed + self.rank)
        for offset in range(self.args.steps):
            start = (offset * self.size + self.rank) * items_per_step
            for index in range(start, start + items_per_step):
                yield index % dataset_size if dataset_size is not None else index

    def log(self, metrics):
        if self.state is not None:
            from accelerate.utils import reduce

            keys = [key for key in metrics if key != "step"]
            values = torch.tensor([metrics[key] for key in keys], dtype=torch.float64, device=self.device)
            metrics = {"step": metrics["step"], **dict(zip(keys, reduce(values, reduction="mean").tolist()))}
        if self.rank == 0:
            print(json.dumps(metrics), flush=True)

    def save(self, trainer, tokenizer=None):
        if self.rank == 0:
            checkpoint.save(trainer, self.args.output, tokenizer=tokenizer)
        if self.state is not None:
            self.state.wait_for_everyone()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    infer = sub.add_parser("infer", help="Generate WAV from text or a SeedTTS-format list")
    infer.add_argument("--model", "--model-dir", "--model_dir", required=True)
    infer.add_argument("--subfolder", default="", help="Checkpoint subfolder in the model repo (nft or dmdr)")
    source = infer.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--list", "--lst", type=Path)
    infer.add_argument("--prompt-text", "--prompt_text")
    infer.add_argument("--prompt-audio", "--prompt_audio", type=Path)
    infer.add_argument("--output", "--output_audio", "--output_dir", type=Path, required=True)
    infer.add_argument("--device", default="cuda")
    infer.add_argument("--seed", type=int, default=1024)
    train = sub.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    data = train.add_mutually_exclusive_group(required=True)
    data.add_argument("--manifest", type=Path, help="SeedTTS list with training text and reference audio")
    data.add_argument("--text-pool", type=Path, help="Synthesis text pool: text[|seconds]")
    train.add_argument("--prompt-pool", type=Path, help="Reference pool: audio_path|transcript[|seconds]")
    train.add_argument("--base", help="HF teacher directory or model ID")

    train.add_argument("--resume", type=Path)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--steps", type=int, required=True)
    train.add_argument("--device", default="cuda")
    train.add_argument("--seed", type=int, default=1024)
    export = sub.add_parser("export")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--tokenizer", help="Tokenizer from the public teacher or training checkpoint")

    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.command == "infer":
        run_inference(args)
    elif args.command == "train":
        if args.steps < 1:
            parser.error("steps must be positive")
        if args.prompt_pool is not None and args.text_pool is None:
            parser.error("--prompt-pool requires --text-pool")
        run = _TrainingRun(args)
        try:
            run.seed(args.seed)
            with ExitStack() as stack:
                train_audio(args, run, stack)
        finally:
            if run.state is not None:
                run.state.destroy_process_group()
    elif args.command == "export":
        trainer = checkpoint.load(args.checkpoint)
        tokenizer = None
        if trainer.model.config.synthesis:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.checkpoint)
        trainer.model.export_policy(args.output, ema=trainer.ema, tokenizer=tokenizer)


def _prepare_audio_batch(model, tokenizer, examples, *, truncate_oversized_text=False):
    import math
    from torch.nn.utils.rnn import pad_sequence

    from .synthesis import prepare, truncate_text_to_duration

    h = model.config.hparams
    sr, hop = h["sampling_rate"], h["hop_size"] * h["latent_hop"]
    max_duration = h.get("max_wav_duration", 60)
    cap = int(max_duration * sr / hop)
    prepared = []
    for example in examples:
        text, target_seconds = example.text, example.target_seconds
        if truncate_oversized_text and target_seconds is not None and example.prompt_seconds is not None:
            budget = max_duration - example.prompt_seconds
            if budget <= 0:
                raise ValueError("Prompt duration leaves no room for target speech")
            if target_seconds > budget:
                text, target_seconds = truncate_text_to_duration(text, budget)
        prepared.append(prepare(
            model, tokenizer, text, example.prompt_audio,
            example.prompt_text if example.prompt_audio is not None else None, training=True,
            target_seconds=target_seconds, prompt_seconds=example.prompt_seconds,
        ))
    embeddings, lengths, prompts, waves, seconds, texts, transcripts = zip(*prepared)
    prompt_frames = [prompt.shape[1] for prompt in prompts]
    total_frames = [min(cap, prefix + max(1, math.ceil(duration * sr / hop)))
                    for prefix, duration in zip(prompt_frames, seconds)]
    target_seconds = [(total - prefix) * hop / sr for total, prefix in zip(total_frames, prompt_frames)]
    device = model.device
    if len(examples) == 1:
        return Batch(embeddings[0], lengths[0], prompts[0], torch.tensor(prompt_frames, device=device),
                     total_frames[0], reward_data=(waves[0], list(transcripts), list(texts), target_seconds))
    if any(wave is None for wave in waves) and any(wave is not None for wave in waves):
        raise ValueError("Use consistently prompted or unprompted examples in a training minibatch")
    waveforms = pad_sequence(waves, batch_first=True) if waves[0] is not None else None
    wave_lengths = torch.tensor([wave.numel() for wave in waves], device=device) if waveforms is not None else None
    return Batch(
        pad_sequence([x[0] for x in embeddings], batch_first=True), torch.cat(lengths),
        pad_sequence([x[0] for x in prompts], batch_first=True), torch.tensor(prompt_frames, device=device),
        max(total_frames),
        reward_data=(waveforms, list(transcripts), list(texts), target_seconds),
        sequence_lengths=torch.tensor(total_frames, device=device), prompt_wav_lengths=wave_lengths,
    )


def train_audio(args, run, stack):
    from transformers import AutoTokenizer

    from .base_model import load_training_base
    from .training_data import LinePool, paired_example, sample_pools

    raw = json.loads(args.config.read_text())
    training = raw.get("training", {})
    if args.manifest is not None:
        lines = args.manifest.read_text(encoding="utf-8").splitlines()
        dataset_size = len(lines)
    else:
        text_pool = LinePool(args.text_pool, stack)
        prompt_pool = LinePool(args.prompt_pool, stack) if args.prompt_pool is not None else None
        dataset_size = None
    if args.resume:
        trainer = checkpoint.load(
            args.resume, device=run.device, training=training, mode=raw.get("mode"),
        )
        tokenizer = AutoTokenizer.from_pretrained(args.resume)
    else:
        if not args.base:
            raise ValueError("Audio training requires --base or --resume")
        model, tokenizer_source = load_training_base(args.base)
        model.enable_lora_training(raw["mode"], raw["lora"]).to(run.device)
        trainer = DMDTrainer(model, TrainConfig(**training))
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    model, settings, mode = trainer.model, trainer.config, trainer.mode
    if model.device.type == "cuda":
        model.vae.to_half()
    advantage = None
    if mode in {"nft", "dmdr"}:
        from .rewards import AudioAdvantages, reward_specs

        specs = reward_specs(raw.get("reward"))
        min_decode_frames = (model.config.hparams["dit_block_size"]
                             if mode == "nft" and model.config.architecture == "ar" else None)
        advantage = AudioAdvantages(model, specs, global_std=raw.get("global_std", False),
                                    candidates_per_batch=settings.reward_candidates_per_batch,
                                    min_decode_frames=min_decode_frames)
    prompts_per_step = settings.prompts_per_step
    if prompts_per_step > 1 and (mode != "dmdr" or model.config.architecture != "nar"
                                 or settings.sample_candidates_per_batch == 1):
        raise ValueError("Multiple prompts per step require grouped NAR DMDR")
    indices = run.indices(trainer, dataset_size, items_per_step=prompts_per_step)
    for _ in range(args.steps):
        examples = []
        for _ in range(prompts_per_step):
            index = next(indices)
            if args.manifest is not None:
                example = paired_example(args.manifest, lines[index])
            else:
                example = sample_pools(text_pool, prompt_pool, args.seed, index)
            examples.append(example)
        model.eval()
        batch = _prepare_audio_batch(model, tokenizer, examples,
                                     truncate_oversized_text=settings.truncate_oversized_text)
        metrics = trainer.step(batch, advantage_fn=advantage)
        if advantage is not None:
            metrics.update(advantage.last_metrics)
        run.log(metrics)
    run.save(trainer, tokenizer)


def run_inference(args):
    import time

    import soundfile as sf
    from transformers import AutoTokenizer

    model = LongCatAudioDiT.from_pretrained(
        args.model, subfolder=args.subfolder, torch_dtype=torch.float32,
    ).to(args.device).eval()
    if model.device.type == "cuda":
        model.vae.to_half()
    tokenizer = AutoTokenizer.from_pretrained(args.model, subfolder=args.subfolder)

    def write(text, output, prompt_audio, prompt_text, seed):
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        result = model.synthesize(text, tokenizer=tokenizer, prompt_audio=prompt_audio,
                                  prompt_text=prompt_text, seed=seed)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        elapsed = time.perf_counter() - start
        sf.write(output, result.waveform.cpu().numpy(), result.sample_rate)
        seconds = result.waveform.numel() / result.sample_rate
        print(json.dumps({"output": str(output), "audio_seconds": seconds,
                          "wall_seconds": elapsed, "real_time_multiple": seconds / elapsed}), flush=True)

    if args.list is None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write(args.text, args.output, args.prompt_audio, args.prompt_text, args.seed)
        return
    if args.prompt_audio is not None or args.prompt_text is not None:
        raise ValueError("Batch prompts are supplied by the list")
    args.output.mkdir(parents=True)
    names = set()
    with args.list.open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            uid, prompt_text, prompt_path, text = line.rstrip("\n").split("|", maxsplit=3)
            if not uid or Path(uid).name != uid or uid in {".", ".."} or uid in names:
                raise ValueError(f"Invalid or duplicate sample ID at line {index + 1}: {uid!r}")
            names.add(uid)
            prompt_audio = args.list.parent / prompt_path if prompt_path else None
            write(text, args.output / f"{uid}.wav", prompt_audio,
                  prompt_text if prompt_audio is not None else None, args.seed + index)


if __name__ == "__main__":
    main()
