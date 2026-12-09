"""PEFT owns tensors; this non-Module controller owns role policy only."""
from __future__ import annotations

import math
import re
from contextlib import contextmanager

import torch
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.lora import LoraLayer

TARGETS = [
    r"transformer_blocks\.\d+\.attn\.to_q",
    r"transformer_blocks\.\d+\.attn\.to_k",
    r"transformer_blocks\.\d+\.attn\.to_v",
    r"transformer_blocks\.\d+\.attn\.to_out\.0",
    r"transformer_blocks\.\d+\.cross_attn\.to_q",
    r"transformer_blocks\.\d+\.cross_attn\.to_k",
    r"transformer_blocks\.\d+\.cross_attn\.to_v",
    r"transformer_blocks\.\d+\.cross_attn\.to_out\.0",
    r"transformer_blocks\.\d+\.ff\.ff\.0\.0",
    r"transformer_blocks\.\d+\.ff\.ff\.2",
]


class Adapters:
    def __init__(self, backbone, settings, *, roles=("policy", "old", "fake")):
        self.backbone = backbone
        self.names = roles
        self.targets = [name for name, module in backbone.named_modules()
                        if isinstance(module, torch.nn.Linear)
                        and any(re.fullmatch(p, name) for p in TARGETS)]
        if not self.targets:
            raise ValueError("No LoRA targets found")
        self.active = None
        self.trainable = frozenset()
        # Adapter construction and initialization must not perturb sampling RNG.
        with torch.random.fork_rng(devices=[]):
            for role in self.names:
                prefix = "fake_" if role == "fake" else ""
                config = LoraConfig(
                    r=int(settings.get(prefix + "lora_dim", 32)),
                    lora_alpha=settings.get(prefix + "lora_alpha", 64),
                    lora_dropout=0., bias="none", use_rslora=False, use_dora=False,
                    target_modules="^(?:" + "|".join(TARGETS) + ")$",
                )
                inject_adapter_in_model(config, backbone, adapter_name=role)
                if role != "old":
                    seed = settings.get(prefix + "adapter_init_seed", 2002 if role == "policy" else 3003)
                    if seed is None:
                        seed = 2002 if role == "policy" else 3003
                    self.initialize(role, int(seed))
        backbone.requires_grad_(False)
        if "old" in self.names:
            self.sync("old", "policy")
        self.activate("policy")

    def layers(self):
        modules = dict(self.backbone.named_modules())
        return [(name, modules[name]) for name in self.targets]

    def named_parameters(self, role):
        if role not in self.names:
            raise ValueError(f"Unavailable adapter {role!r}; available={self.names}")
        return [(f"{name}.lora_{ab}.{role}.weight", getattr(layer, f"lora_{ab}")[role].weight)
                for name, layer in self.layers() for ab in ("A", "B")]

    def parameters(self, role):
        return [p for _, p in self.named_parameters(role)]

    @torch.no_grad()
    def initialize(self, role, seed):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        params = self.parameters(role)
        for a, b in zip(params[::2], params[1::2]):
            bound = 1 / math.sqrt(a.shape[1])
            value = torch.empty(a.shape, dtype=a.dtype, device="cpu")
            value.uniform_(-bound, bound, generator=rng)
            a.copy_(value.to(a.device))
            b.zero_()

    def train_only(self, *roles):
        if not set(roles) <= set(self.names) or "old" in roles:
            raise ValueError(f"Invalid trainable roles {roles}")
        self.trainable = frozenset(roles)
        for role in self.names:
            for p in self.parameters(role):
                p.requires_grad_(role in self.trainable)

    def activate(self, role):
        if role is not None and role not in self.names:
            raise ValueError(f"Unavailable adapter {role!r}")
        for _, layer in self.layers():
            if not isinstance(layer, LoraLayer):
                raise TypeError("PEFT layer was replaced after construction")
            layer.enable_adapters(role is not None)
            if role is not None:
                layer.set_adapter(role)
        self.active = role
        self.train_only(*self.trainable)

    @contextmanager
    def scope(self, role, trainable=()):
        previous = self.active, self.trainable
        self.train_only(*trainable)
        self.activate(role)
        try:
            yield
        finally:
            self.train_only(*previous[1])
            self.activate(previous[0])

    @torch.no_grad()
    def sync(self, target, source, decay=0.):
        if not 0 <= decay <= 1:
            raise ValueError("EMA decay must lie in [0, 1]")
        pairs = list(zip(self.parameters(target), self.parameters(source)))
        if any(a.shape != b.shape for a, b in pairs):
            raise ValueError("Cannot synchronize adapters with different ranks")
        for a, b in pairs:
            a.mul_(decay).add_(b, alpha=1 - decay)
