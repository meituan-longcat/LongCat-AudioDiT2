"""Load pretrained teachers from either release's Hugging Face layout."""
from __future__ import annotations

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from transformers import PretrainedConfig
from transformers.tokenization_utils_base import TOKENIZER_CONFIG_FILE
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME
from transformers.utils.hub import cached_file, get_checkpoint_shard_files

from .config import LongCatAudioDiTConfig
from .model import LongCatAudioDiT


def _v1_weight_name(name):
    if name.startswith("transformer."):
        name = name.replace("transformer.blocks.", "transformer.transformer_blocks.", 1)
        name = name.replace(".self_attn.", ".attn.", 1)
        name = name.replace(".ffn.ff.0.", ".ff.ff.0.0.", 1)
        name = name.replace(".ffn.ff.3.", ".ff.ff.2.", 1)
        return "generator." + name
    if name.startswith("vae."):
        if name.endswith(".weight_g"):
            return name.removesuffix(".weight_g") + ".parametrizations.weight.original0"
        if name.endswith(".weight_v"):
            return name.removesuffix(".weight_v") + ".parametrizations.weight.original1"
    return name


def _load_v1(source, raw):
    hparams = {
        **raw,
        "num_mels": raw["latent_dim"],
        "hop_size": 1,
        # Published v1 models add an intermediate long skip after block eight.
        "dit_long_skip_layer": 8 if raw.get("dit_long_skip") else None,
    }
    config = LongCatAudioDiTConfig(
        architecture="nar", family="pretrained", hparams=hparams, merged=True,
        synthesis={"text_encoder": raw["text_encoder_config"], "vae": raw["vae_config"]},
    )
    with init_empty_weights():
        model = LongCatAudioDiT(config)

    weights = cached_file(source, SAFE_WEIGHTS_NAME, _raise_exceptions_for_missing_entries=False)
    if weights is None:
        index = cached_file(source, SAFE_WEIGHTS_INDEX_NAME)
        files, _ = get_checkpoint_shard_files(source, index)
    else:
        files = [weights]

    state = {}
    for filename in files:
        for key, tensor in load_file(filename, device="cpu").items():
            name = _v1_weight_name(key)
            if name in state:
                raise ValueError(f"Duplicate AudioDiT v1 tensor: {name}")
            state[name] = tensor.float() if tensor.is_floating_point() else tensor

    # A safetensors archive may store only one name of the tied UMT5 embedding.
    shared, encoder = "text_encoder.shared.weight", "text_encoder.encoder.embed_tokens.weight"
    if shared in state and encoder not in state:
        state[encoder] = state[shared]
    elif encoder in state and shared not in state:
        state[shared] = state[encoder]
    model.load_state_dict(state, strict=True, assign=True)
    model.text_encoder.tie_weights()
    return model.eval()


def load_training_base(source):
    """Return the training teacher and the location of its tokenizer."""
    raw, _ = PretrainedConfig.get_config_dict(source)
    if raw.get("model_type") == "audiodit":
        model = _load_v1(source, raw)
        bundled_tokenizer = cached_file(
            source, TOKENIZER_CONFIG_FILE, _raise_exceptions_for_missing_entries=False,
        )
        return model, source if bundled_tokenizer else raw["text_encoder_model"]
    return LongCatAudioDiT.from_pretrained(source, torch_dtype=torch.float32), source
