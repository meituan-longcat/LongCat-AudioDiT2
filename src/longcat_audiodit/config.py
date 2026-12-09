"""Versioned model contract; runtime paths and training state are not model config."""
from __future__ import annotations

from copy import deepcopy

from transformers import PretrainedConfig


class AudioDiTVaeConfig(PretrainedConfig):
    model_type = "audiodit_vae"

    def __init__(
        self,
        in_channels: int = 1,
        channels: int = 128,
        c_mults: list[int] | None = None,
        strides: list[int] | None = None,
        latent_dim: int = 64,
        encoder_latent_dim: int = 128,
        use_snake: bool = True,
        downsample_shortcut: str = "averaging",
        upsample_shortcut: str = "duplicating",
        out_shortcut: str = "averaging",
        in_shortcut: str = "duplicating",
        final_tanh: bool = False,
        downsampling_ratio: int = 2048,
        sample_rate: int = 24000,
        scale: float = 0.71,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.in_channels = in_channels
        self.channels = channels
        self.c_mults = c_mults if c_mults is not None else [1, 2, 4, 8, 16]
        self.strides = strides if strides is not None else [2, 4, 4, 8, 8]
        self.latent_dim = latent_dim
        self.encoder_latent_dim = encoder_latent_dim
        self.use_snake = use_snake
        self.downsample_shortcut = downsample_shortcut
        self.upsample_shortcut = upsample_shortcut
        self.out_shortcut = out_shortcut
        self.in_shortcut = in_shortcut
        self.final_tanh = final_tanh
        self.downsampling_ratio = downsampling_ratio
        self.sample_rate = sample_rate
        self.scale = scale


MODEL_FIELDS = {
    "num_mels", "hop_size", "latent_hop", "sampling_rate", "sigma", "max_wav_duration",
    "gradient_checkpointing", "dit_dim", "dit_depth", "dit_heads", "dit_text_dim",
    "dit_ff_mult", "dit_long_skip", "dit_long_skip_layer", "dit_block_size",
}
DMD_FIELDS = {
    "lora_dim", "lora_alpha", "fake_lora_dim", "fake_lora_alpha",
    "adapter_init_seed", "fake_adapter_init_seed", "dmd_distill_steps", "renoise_min_time",
    "renoise_max_time", "real_guidance_strength", "d_dmd", "max_total_duration",
}


class HParams(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class LongCatAudioDiTConfig(PretrainedConfig):
    model_type = "longcat_audiodit"

    def __init__(self, architecture="nar", family="dmd", hparams=None,
                 inference_only=False, merged=False, training_mode=None, synthesis=None,
                 schema_version=1, **kwargs):
        super().__init__(**kwargs)
        if architecture not in {"nar", "ar"}:
            raise ValueError("architecture must be nar or ar")
        if family not in {"dmd", "pretrained"}:
            raise ValueError("family must be dmd or pretrained")
        if schema_version != 1:
            raise ValueError(f"Unsupported model schema {schema_version}")
        self.architecture = architecture
        self.family = family
        source = deepcopy(dict(hparams or {}))
        self.hparams = {k: v for k, v in source.items() if k in MODEL_FIELDS}
        if "dmdr" in source:
            self.hparams["dmdr"] = {k: v for k, v in source["dmdr"].items() if k in DMD_FIELDS}
        if training_mode not in {None, "nft", "dmd", "dmdr"}:
            raise ValueError("training_mode must be nft, dmd or dmdr")
        if training_mode is not None and (training_mode == "nft") != (family == "pretrained"):
            raise ValueError("NFT requires flow sampling; DMD and DMDR require distilled sampling")
        self.training_mode = training_mode
        self.merged = bool(merged)
        self.synthesis = deepcopy(synthesis)
        self.inference_only = bool(inference_only) or self.merged
        self.schema_version = schema_version
        self.architectures = ["LongCatAudioDiT"]

    def validated_hparams(self):
        h = HParams(deepcopy(self.hparams))
        required = {"dit_dim", "dit_depth", "dit_heads", "dit_text_dim", "num_mels",
                    "hop_size", "latent_hop", "sampling_rate"}
        missing = required - h.keys()
        if missing:
            raise ValueError(f"Missing model dimensions: {sorted(missing)}")
        defaults = dict(
            dit_long_skip_layer=None, sigma=0.0, dit_ff_mult=2,
            gradient_checkpointing=False, dit_long_skip=False, dit_block_size=2,
        )
        for key, value in defaults.items():
            h.setdefault(key, value)
        if any(h[name] <= 0 for name in required):
            raise ValueError("Model dimensions and audio rates must be positive")
        layer = h.dit_long_skip_layer
        if layer is not None and (
            self.architecture != "nar" or not h.dit_long_skip
            or type(layer) is not int or not 1 <= layer <= h.dit_depth
        ):
            raise ValueError("dit_long_skip_layer must select a layer in a NAR model with long skips")
        if h.dit_dim % h.dit_heads:
            raise ValueError("dit_dim must be divisible by dit_heads")
        d = h.setdefault("dmdr", {})
        if self.family == "dmd":
            for key in ("lora_dim", "fake_lora_dim", "dmd_distill_steps"):
                if int(d.get(key, 4)) < 1:
                    raise ValueError(f"{key} must be positive")
            if not 0 <= d.get("renoise_min_time", .02) <= d.get("renoise_max_time", .98) <= 1:
                raise ValueError("renoise range must lie in [0, 1]")
        return h


def backbone_kwargs(h):
    return dict(
        dim=h.dit_dim, depth=h.dit_depth, heads=h.dit_heads,
        dim_head=h.dit_dim // h.dit_heads, ff_mult=h.dit_ff_mult,
        text_dim=h.dit_text_dim, gradient_checkpointing=h.gradient_checkpointing,
        long_skip=h.dit_long_skip,
    )
