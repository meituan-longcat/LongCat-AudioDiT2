"""Example of a binary reward based on the expected speech duration."""

import string
from math import isfinite
from unicodedata import category

from .rewards import RewardBatch


def _text_length(text: str) -> int:
    return sum(
        not (char.isspace() or char in string.punctuation or category(char).startswith("P"))
        for char in text
    )


def build_scorer(*, device, relative_tolerance=0.20):
    """Score durations within the tolerance band, with a 0.3-second minimum half-width."""
    if not isfinite(relative_tolerance) or relative_tolerance < 0:
        raise ValueError("relative_tolerance must be a finite nonnegative number")

    def score(batch: RewardBatch) -> list[float]:
        expected = list(batch.target_seconds)
        if batch.prompt_lengths is not None and batch.prompt_texts is not None:
            for i, (samples, reference, text) in enumerate(
                zip(batch.prompt_lengths.tolist(), batch.prompt_texts, batch.texts, strict=True)
            ):
                chars = _text_length(reference)
                if chars >= 2 and samples > 0:
                    seconds_per_char = samples / batch.sample_rate / chars
                    expected[i] = seconds_per_char * _text_length(text)

        scores = []
        for samples, target in zip(batch.lengths.tolist(), expected, strict=True):
            seconds = samples / batch.sample_rate
            half_width = max(target * relative_tolerance, 0.30)
            scores.append(float(seconds >= 1.0 and target - half_width <= seconds <= target + half_width))
        return scores

    return score
