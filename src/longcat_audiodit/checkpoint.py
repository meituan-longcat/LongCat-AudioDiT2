"""Save and restore model and optimizer state at committed step boundaries."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import torch
from safetensors.torch import load_file

from .config import LongCatAudioDiTConfig
from .training import DMDTrainer, TrainConfig


def save(trainer, directory, *, tokenizer=None):
    if trainer._in_step or trainer._failed:
        raise RuntimeError("Checkpoints are only valid after a complete optimizer/EMA/old-sync step")
    destination = Path(directory)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        if trainer.model.config.synthesis:
            model_state = {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}
            tied = "text_encoder.encoder.embed_tokens.weight"
            model_state[tied] = model_state[tied].clone()
        else:
            model_state = None
        trainer.model.save_pretrained(temp, state_dict=model_state,
                                      safe_serialization=True, max_shard_size="20GB")
        torch.save(dict(
            optimizers={r: o.state_dict() for r, o in trainer.optimizers.items()},
            ema=trainer.ema,
        ), temp / "training.pt")
        (temp / "training.json").write_text(json.dumps(dict(
            step=trainer.step_index,
            train_config=asdict(trainer.config),
        ), indent=2) + "\n")
        if tokenizer is not None:
            tokenizer.save_pretrained(temp)
        # The completed directory is the commit marker; partial writes are never resumed.
        os.rename(temp, destination)
    except BaseException:
        shutil.rmtree(temp)
        raise


def load(directory, *, device="cpu", training=None, mode=None):
    from .model import LongCatAudioDiT

    path = Path(directory)
    metadata = json.loads((path / "training.json").read_text())
    config = LongCatAudioDiTConfig.from_pretrained(path)
    saved = TrainConfig(**metadata["train_config"])
    settings = replace(saved, **training) if training else saved
    saved_mode = config.training_mode or ("dmdr" if saved.nft_weight else "dmd")
    add_old_policy = saved_mode == "dmd" and mode == "dmdr"
    if mode is not None and mode != saved_mode:
        if not add_old_policy:
            raise ValueError(f"Cannot resume a {saved_mode} checkpoint in {mode} mode")
        config.training_mode = "dmdr"
    # Instantiate explicitly to keep training parameters FP32, even if HF loading defaults change.
    model = LongCatAudioDiT(config)
    filename = path / "model.safetensors"
    if filename.is_file():
        incompatible = model.load_state_dict(load_file(str(filename)), strict=not add_old_policy)
    else:
        from transformers.modeling_utils import load_sharded_checkpoint
        incompatible = load_sharded_checkpoint(model, path, strict=not add_old_policy, prefer_safe=True)
    if add_old_policy:
        adapters = model.generator.adapters
        old = {"generator.transformer." + name for name, _ in adapters.named_parameters("old")}
        if set(incompatible.missing_keys) - old or incompatible.unexpected_keys:
            raise ValueError(f"Unexpected DMD checkpoint differences: {incompatible}")
        adapters.sync("old", "policy")
    model = model.to(device)
    trainer = DMDTrainer(model, settings)
    state = torch.load(path / "training.pt", map_location="cpu", weights_only=False)
    for role, optimizer in trainer.optimizers.items():
        optimizer.load_state_dict(state["optimizers"][role])
        # Keep the moments but use any training hyperparameters supplied for this run.
        lr_key = f"{role}_lr"
        lr = getattr(settings, lr_key)
        warmup_changed = role == "policy" and settings.policy_warmup_steps != saved.policy_warmup_steps
        lr_changed = lr != getattr(saved, lr_key) or warmup_changed
        for group in optimizer.param_groups:
            if lr_changed:
                group["lr"] = lr
            if settings.betas != saved.betas:
                group["betas"] = settings.betas
            if role == "policy" and settings.weight_decay != saved.weight_decay:
                group["weight_decay"] = settings.weight_decay
    if trainer.ema is not None and state["ema"] is not None:
        trainer.ema = {name: value.to(device) for name, value in state["ema"].items()}
    trainer.step_index = metadata["step"]
    return trainer
