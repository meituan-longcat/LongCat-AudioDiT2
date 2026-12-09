"""Example of a standalone binary pinyin reward using Paraformer-zh."""

import re
import string

import cn2an
from funasr import AutoModel
from pypinyin import Style, lazy_pinyin
from torchaudio.functional import resample
from zhconv import convert
from zhon.hanzi import punctuation

from longcat_audiodit.rewards import RewardBatch


_PUNCTUATION = str.maketrans({char: " " for char in string.punctuation + punctuation})


def pinyin_tokens(text: str) -> list[str]:
    text = text.translate(_PUNCTUATION).lower()
    text = re.sub(r"[0-9]+", lambda match: cn2an.an2cn(int(match[0])), text)
    syllables = lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True)
    return " ".join(syllables).split()


def build_scorer(*, device, model_dir):
    asr = AutoModel(model=model_dir, device=str(device), disable_update=True)

    def score(batch: RewardBatch) -> list[float]:
        scores = [0.0] * len(batch.texts)
        indices, audio = [], []
        for i, length in enumerate(batch.lengths.tolist()):
            if length == 0:
                continue
            waveform = batch.waveforms[i, :length].float().cpu()
            if batch.sample_rate != 16000:
                waveform = resample(waveform, batch.sample_rate, 16000)
            indices.append(i)
            audio.append(waveform.numpy())
        if audio:
            results = asr.generate(input=audio, batch_size_s=300, disable_pbar=True)
            for i, result in zip(indices, results, strict=True):
                hypothesis = pinyin_tokens(convert(result["text"], "zh-cn"))
                reference = pinyin_tokens(batch.texts[i])
                scores[i] = float(hypothesis == reference)
        return scores

    return score
