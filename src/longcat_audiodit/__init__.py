"""Import once to register the installed LongCat-AudioDiT2 model classes."""
from transformers import AutoConfig, AutoModel

from .config import LongCatAudioDiTConfig
from .model import AudioOutput, LongCatAudioDiT

AutoConfig.register(LongCatAudioDiTConfig.model_type, LongCatAudioDiTConfig, exist_ok=True)
AutoModel.register(LongCatAudioDiTConfig, LongCatAudioDiT, exist_ok=True)

__all__ = ["AudioOutput", "LongCatAudioDiTConfig", "LongCatAudioDiT"]
