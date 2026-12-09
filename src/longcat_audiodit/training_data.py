"""Text and reference-audio sources for the training CLI."""
from __future__ import annotations

import math
import mmap
import random
from array import array
from pathlib import Path
from typing import NamedTuple


class Example(NamedTuple):
    text: str
    prompt_text: str
    prompt_audio: Path | None
    target_seconds: float | None
    prompt_seconds: float | None = None


def optional_duration(value, label):
    if not value.strip():
        return None
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{label} duration must be finite and positive")
    return seconds


def paired_example(path, line):
    _, prompt_text, audio, text, *time = line.split("|", maxsplit=4)
    seconds = optional_duration(time[0], "Target synthesis") if time else None
    return Example(text, prompt_text, path.parent / audio if audio else None, seconds)


class LinePool:
    """Index UTF-8 rows by byte offset without keeping decoded copies in memory."""

    def __init__(self, path, stack):
        self.path = path
        handle = stack.enter_context(path.open("rb"))
        if handle.seek(0, 2) == 0:
            raise ValueError(f"Empty training pool: {path}")
        self.data = stack.enter_context(mmap.mmap(handle.fileno(), length=0, access=mmap.ACCESS_READ))
        self.offsets = array("Q")
        start = 0
        for line in iter(self.data.readline, b""):
            if line.strip():
                self.offsets.append(start)
            start += len(line)
        if not self.offsets:
            raise ValueError(f"Empty training pool: {path}")

    def draw(self, rng):
        self.data.seek(self.offsets[rng.randrange(len(self.offsets))])
        return self.data.readline().decode("utf-8").strip()


def sample_pools(text_pool, prompt_pool, seed, index):
    # The run's seed and sample index fix both draws.
    rng = random.Random(f"{seed}:{index}")
    row = text_pool.draw(rng)
    text, separator, target_time = row.rpartition("|")
    if not separator:
        text, target_time = row, ""
    target_seconds = optional_duration(target_time, "Target synthesis")
    if prompt_pool is None:
        return Example(text, "", None, target_seconds)
    fields = prompt_pool.draw(rng).split("|", maxsplit=2)
    if len(fields) < 2 or not fields[0] or not fields[1].strip():
        raise ValueError(f"Expected audio_path|transcript[|seconds] in {prompt_pool.path}")
    path, prompt_text, *prompt_time = fields
    prompt_seconds = optional_duration(prompt_time[0], "Prompt") if prompt_time else None
    return Example(text, prompt_text, prompt_pool.path.parent / path, target_seconds, prompt_seconds)
