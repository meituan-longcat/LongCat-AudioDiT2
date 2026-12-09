"""One model contract for differentiable velocity and explicit latent sampling."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass

import torch
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .config import DMD_FIELDS, LongCatAudioDiTConfig, backbone_kwargs
from .core.ar import ARKernels
from .core.ar_flow import ARFlowSampler
from .core.backbone import BlockDiT, CrossDiT
from .core.bcfm import BCFM
from .core.cfm import CFM
from .core.nar import NARKernels


class Roles:
    ADAPTER_POLICY, ADAPTER_OLD, ADAPTER_FAKE = "policy", "old", "fake"

    def setup(self, config):
        self.adapters = None
        if not config.merged and (config.family == "dmd" or config.training_mode == "nft"):
            from .adapters import Adapters
            modes = {"nft": ("policy", "old"), "dmd": ("policy", "fake"),
                     "dmdr": ("policy", "old", "fake")}
            roles = ("policy",) if config.inference_only else modes[config.training_mode or "dmdr"]
            self.adapters = Adapters(self.transformer, self.hparams["dmdr"], roles=roles)
        self._active_role = "policy"
        d = self.hparams["dmdr"]
        self.distill_steps = d.get("dmd_distill_steps", 4)
        self.gen_time_interval = 1.0 / self.distill_steps
        ar = isinstance(self, ARGenerator)
        self.gen_times = [self.gen_time_interval * i for i in range(self.distill_steps + int(ar))]
        self.renoise_min_time = d.get("renoise_min_time", .02)
        self.renoise_max_time = d.get("renoise_max_time", .98)
        self.real_guidance_strength = d.get("real_guidance_strength", 1.)
        self.d_dmd = d.get("d_dmd", False)
        if ar:
            h = self.hparams
            frames = int(d.get("max_total_duration", 60) * h.sampling_rate / (h.hop_size * h.latent_hop))
            self.max_blocks = (frames + self.block_size - 1) // self.block_size

    def set_adapter(self, role):
        if self.adapters is not None:
            self.adapters.activate(role)
        self._active_role = role

    def get_policy_group_model(self, role):
        if role not in ("policy", "old"):
            raise ValueError(f"Invalid policy role {role!r}")
        return self.transformer

    def get_teacher_group_model(self, role):
        if role not in (None, "fake"):
            raise ValueError(f"Invalid teacher role {role!r}")
        return self.transformer


class NARGenerator(NARKernels, Roles, CFM):
    pass


class ARGenerator(ARKernels, ARFlowSampler, Roles, BCFM):
    pass


@dataclass
class AudioOutput(ModelOutput):
    velocity: torch.Tensor | None = None
    latent: torch.Tensor | None = None
    actual_lens: torch.Tensor | None = None


class LongCatAudioDiT(PreTrainedModel):
    config_class = LongCatAudioDiTConfig
    base_model_prefix = "generator"
    main_input_name = "text"
    _tied_weights_keys = [r"text_encoder.encoder.embed_tokens.weight"]

    def __init__(self, config):
        super().__init__(config)
        h = config.validated_hparams()
        ar = config.architecture == "ar"
        kwargs = backbone_kwargs(h)
        backbone = BlockDiT(**kwargs) if ar else CrossDiT(long_skip_layer=h.dit_long_skip_layer, **kwargs)
        cls = ARGenerator if ar else NARGenerator
        self.generator = cls(hparams=h, transformer=backbone)
        self.generator.setup(config)
        if config.synthesis:
            from transformers import UMT5Config, UMT5EncoderModel
            from .config import AudioDiTVaeConfig
            from .vae import AudioDiTVae
            self.text_encoder = UMT5EncoderModel(UMT5Config(**config.synthesis["text_encoder"]))
            self.vae = AudioDiTVae(AudioDiTVaeConfig(**config.synthesis["vae"]))
            self.text_encoder.requires_grad_(False)
            self.vae.requires_grad_(False)
        self.post_init()

    def _init_weights(self, module):
        pass  # Numerical core owns initialization; never initialize twice.

    def forward(self, x, time, text, text_len, *, role="policy", **kwargs):
        """Differentiable velocity prediction; the trainer owns the backward phase."""
        if self.generator.adapters is not None:
            trainable = (role,) if self.training and not self.config.inference_only and role in ("policy", "fake") else ()
            self.generator.adapters.train_only(*trainable)
            self.generator.set_adapter(role)
        result = self.generator.transformer(x=x, time=time, text=text, text_len=text_len, **kwargs)
        return AudioOutput(velocity=result["last_hidden_state"])

    @torch.no_grad()
    def sample(self, text, text_len, *, seed=None, role="policy", **kwargs):
        """Sample latents; restore mode, adapter/grad policy and seeded RNG on exit."""
        device = text.device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        rng_scope = torch.random.fork_rng(devices=devices) if seed is not None else nullcontext()
        training = self.training
        g = self.generator
        dmd = self.config.family == "dmd"
        previous_role = g._active_role
        role_scope = g.adapters.scope(role) if g.adapters is not None else nullcontext()
        try:
            with rng_scope, role_scope:
                if seed is not None:
                    torch.set_rng_state(torch.Generator(device="cpu").manual_seed(seed).get_state())
                    if device.type == "cuda":
                        with torch.cuda.device(device):
                            torch.cuda.manual_seed(seed)
                self.eval()
                g._active_role = role
                if dmd:
                    value = g.sample_generator(text=text, text_len=text_len, **kwargs)
                    latent, lens = value if self.config.architecture == "ar" else (value, None)
                elif self.config.architecture == "ar" and "guidance_method" in kwargs:
                    latent, lens, _ = g.sample_generator_cfg(text=text, text_len=text_len, **kwargs)
                else:
                    latent, _ = g.sample_latent_wavvae(text=text, text_len=text_len, **kwargs)
                    lens = None
                return AudioOutput(latent=latent, actual_lens=lens)
        finally:
            self.train(training)
            g._active_role = previous_role

    def synthesize(self, text, *, tokenizer, prompt_audio=None, prompt_text=None, seed=1024):
        """Synthesize one text to a mono waveform using the bundled encoder and codec."""
        from .synthesis import synthesize
        return synthesize(self, tokenizer, text, prompt_audio=prompt_audio,
                          prompt_text=prompt_text, seed=seed)

    def enable_lora_training(self, mode, settings):
        """Start LoRA training from a merged HF model, retaining its frozen codec."""
        if not self.config.merged or self.generator.adapters is not None:
            raise ValueError("Start LoRA training from a merged Hugging Face model")
        if mode not in {"nft", "dmd", "dmdr"}:
            raise ValueError(f"Unknown training mode: {mode}")
        if self.config.family == "dmd":
            raise ValueError("Start post-training from a pretrained or NFT teacher")
        self.config.family = "pretrained" if mode == "nft" else "dmd"
        self.config.training_mode = mode
        self.config.inference_only = self.config.merged = False
        self.config.hparams["dmdr"] = deepcopy({k: v for k, v in settings.items() if k in DMD_FIELDS})
        self.generator.hparams = self.config.validated_hparams()
        self.generator.setup(self.config)
        return self

    def export_policy(self, directory, *, ema=None, tokenizer=None):
        """Export one FP32 model, folding the policy or policy EMA into the base."""
        from accelerate import init_empty_weights

        if self.generator.adapters is None:
            raise ValueError("Export expects a trained LoRA policy")
        config = deepcopy(self.config)
        config.inference_only = config.merged = True
        config.training_mode = None
        config.hparams["gradient_checkpointing"] = False
        with init_empty_weights():
            model = type(self)(config)
        source = self.state_dict()
        adapter = self.generator.adapters
        weights = ema if ema is not None else dict(adapter.named_parameters("policy"))
        state = {}
        for key in model.state_dict():
            if key in source:
                state[key] = source[key].detach().float().cpu()
                continue
            name, suffix = key.rsplit(".", 1)
            candidate = f"{name}.base_layer.{suffix}"
            if candidate not in source:
                raise ValueError(f"Missing export tensor {key}")
            base = source[candidate].detach().float().cpu()
            if suffix == "weight":
                layer_name = name.removeprefix("generator.transformer.")
                layer = self.generator.transformer.get_submodule(layer_name)
                a, b = (weights[f"{layer_name}.lora_{ab}.policy.weight"].detach().float().cpu()
                        for ab in ("A", "B"))
                base = torch.addmm(base, b, a, alpha=layer.scaling["policy"])
            state[key] = base
        model.load_state_dict(state, strict=True, assign=True)
        if config.synthesis:
            model.text_encoder.tie_weights()
        model.eval().save_pretrained(directory, safe_serialization=True, max_shard_size="5GB")
        if tokenizer is not None:
            tokenizer.save_pretrained(directory)
