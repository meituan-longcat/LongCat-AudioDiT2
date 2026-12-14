# LongCat-AudioDiT2

**Unified Post-Training for Autoregressive and Non-Autoregressive Diffusion TTS**

<div align="center">
  <img src="assets/LongCat-AudioDiT.svg" width="45%" alt="LongCat-AudioDiT2 logo" />
</div>

<hr />

<div align="center">
  <a href="https://arxiv.org/abs/2612.16022"><img alt="Paper" src="https://img.shields.io/badge/arXiv-2612.16022-b31b1b" /></a>
  <a href="https://github.com/meituan-longcat/LongCat-AudioDiT2"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-LongCatAudioDiT2-a4b5d5?logo=github&amp;logoColor=white" /></a>
  <a href="./README_zh.md"><img src="https://img.shields.io/badge/README-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0075ca" alt="简体中文" /></a>
</div>

<div align="center">
  <a href="https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B"><img alt="Hugging Face NAR 3.5B" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-NAR%203.5B-ffc107" /></a>
  <a href="https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B"><img alt="Hugging Face AR 2.5B" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-AR%202.5B-ffc107" /></a>
</div>

<div align="center">
  <a href="./assets/wechat_official_accounts.jpg"><img alt="WeChat" src="https://img.shields.io/badge/WeChat-LongCat-brightgreen?logo=wechat&amp;logoColor=white" /></a>
  <a href="https://x.com/Meituan_LongCat"><img alt="Twitter (X)" src="https://img.shields.io/badge/Twitter-LongCat-555555?logo=x&amp;logoColor=white" /></a>
  <a href="./LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-f5de53" /></a>
</div>

## Introduction

LongCat-AudioDiT2 builds on [LongCat-AudioDiT](https://github.com/meituan-longcat/LongCat-AudioDiT) by introducing a block-autoregressive variant and a unified post-training framework for both autoregressive (AR) and non-autoregressive (NAR) diffusion TTS. The framework combines few-step distillation with reinforcement learning.

We release Hugging Face-compatible weights, a unified inference API, and PEFT LoRA post-training code. Negative-aware Fine-Tuning (NFT) uses speech rewards to improve generation. Distribution Matching Distillation (DMD) distills a teacher into a few-step generator. DMDR combines DMD and NFT in a single training run.

In our experiments, simple speech rewards improve robustness and speech quality, while few-step distillation speeds up inference by 7–20×. Adding reinforcement learning during distillation reduces the performance loss, and the full post-training pipeline requires no paired speech supervision. Our ablations show that reinforcing the teacher before distillation yields larger gains than adding reinforcement learning during student distillation, suggesting that teacher quality is the main bottleneck in distillation.

![LongCat-AudioDiT2 overview showing joint DMD and diffusionNFT post-training for NAR and AR models](assets/architecture.png)


## Results on the Seed Benchmark

| Model | ZH CER (%) ↓ | ZH SIM ↑ | EN WER (%) ↓ | EN SIM ↑ | ZH-Hard CER (%) ↓ | ZH-Hard SIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AuK | 1.02 | 0.814 | **1.02** | 0.788 | 5.91 | 0.782 |
| Qwen-Audio-3.0-Gen-Preview | 1.06 | 0.819 | 1.61 | 0.805 | 8.25 | **0.808** |
| Seed-DiT | 1.18 | 0.809 | 1.73 | 0.790 | - | - |
| F5R-TTS | 1.37 | 0.754 | - | - | 8.79 | 0.718 |
| ZipVoice | 1.40 | 0.751 | 1.64 | 0.668 | - | - |
| Qwen-Audio-3.0-TTS | **0.84** | 0.792 | 1.54 | 0.762 | 7.00 | 0.768 |
| CosyVoice3.5 | 0.87 | 0.797 | 1.57 | 0.738 | 5.71 | 0.786 |
| VoxCPM2 | 0.97 | 0.795 | 1.84 | 0.753 | 8.13 | 0.753 |
| Seed-ICL | 1.12 | 0.796 | 2.25 | 0.762 | 7.59 | 0.776 |
| Qwen3-TTS | 1.22 | 0.770 | 1.23 | 0.717 | 6.76 | 0.748 |
| **Pretrained** | | | | | | |
| LongCat-AudioDiT-NAR-3.5B-16step | 1.11 | **0.822** | 1.52 | 0.807 | 6.18 | 0.801 |
| LongCat-AudioDiT2-AR-2.5B-16step | 1.36 | 0.809 | 2.34 | 0.779 | 7.04 | 0.788 |
| **Reinforcement learning (NFT)** | | | | | | |
| LongCat-AudioDiT2-NAR-3.5B-NFT | 1.08 | **0.822** | 1.31 | **0.808** | 5.01 | 0.798 |
| LongCat-AudioDiT2-AR-2.5B-NFT | 1.23 | 0.811 | 1.76 | 0.786 | 6.41 | 0.786 |
| **Reinforcement learning + distillation (DMDR)** | | | | | | |
| LongCat-AudioDiT2-AR-2.5B-2step-dmdr | 1.13 | 0.756 | 1.58 | 0.701 | 7.02 | 0.727 |
| LongCat-AudioDiT2-NAR-3.5B-2step-dmdr | 1.29 | 0.793 | 1.31 | 0.735 | **4.72** | 0.761 |

### Inference speed

We measures RTFx on Seed-ZH using one NVIDIA H800, with LoRA adapters attached during evaluation of the post-trained models.

| Model | RTFx ↑ |
| --- | ---: |
| F5-TTS | 7.49 |
| ZipVoice | 8.36 |
| Qwen3-TTS | 0.89 |
| VoxCPM2 | 2.50 |
| LongCat-AudioDiT2-AR-2.5B-2step-dmdr | 11.46 |
| LongCat-AudioDiT2-NAR-3.5B-2step-dmdr | **33.62** |

## Installation

Use Python 3.10 or newer. The examples below use CUDA. Run the commands from the directory containing `pyproject.toml` and `configs/`.

```bash
# Inference
python -m pip install .

# Training with PEFT
python -m pip install '.[train]'
```

## Inference

### Command line

Set `--model` to the [NAR](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B) or [AR](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B) Hugging Face repository ID. Select `nft` or `dmdr` with `--subfolder`. Output audio is mono at 24 kHz.

```bash
MODEL=meituan-longcat/LongCat-AudioDiT2-NAR-3.5B
VARIANT=nft

# Text-to-speech
longcat-audiodit infer --model "$MODEL" --subfolder "$VARIANT" \
  --text "雨停以后，我们沿着河边散步。" --output speech.wav

# Voice cloning
longcat-audiodit infer --model "$MODEL" --subfolder "$VARIANT" \
  --text "雨停以后，我们沿着河边散步。" \
  --prompt-audio assets/prompt.wav --prompt-text "小偷却一点也不气馁，继续在抽屉里翻找。" \
  --output cloned.wav

# Batch inference
longcat-audiodit infer --model "$MODEL" --subfolder "$VARIANT" --list meta.lst --output generated
```

For a downloaded checkpoint, pass the local `nft/` or `dmdr/` directory as `--model` and omit `--subfolder`.

The voice-cloning examples use the bundled [reference audio](assets/prompt.wav) and its transcript. Save the following rows to `meta.lst` in the repository root for batch inference. The list uses the SeedTTS format, `uid|prompt_text|prompt_wav_path|gen_text`. Relative audio paths are resolved from the list's directory. For text-only synthesis, leave both prompt fields empty.

```text
sample-001|小偷却一点也不气馁，继续在抽屉里翻找。|assets/prompt.wav|雨停以后，我们沿着河边散步。
sample-002|||The station is just across the bridge.
```

### Python API

```python
import soundfile as sf
from transformers import AutoTokenizer
from longcat_audiodit import LongCatAudioDiT

source = "meituan-longcat/LongCat-AudioDiT2-NAR-3.5B"
variant = "nft"
model = LongCatAudioDiT.from_pretrained(source, subfolder=variant).to("cuda").eval()
model.vae.to_half()
tokenizer = AutoTokenizer.from_pretrained(source, subfolder=variant)

speech = model.synthesize("雨停以后，我们沿着河边散步。", tokenizer=tokenizer, seed=1024)
sf.write("speech.wav", speech.waveform.cpu().numpy(), speech.sample_rate)

cloned = model.synthesize(
    "雨停以后，我们沿着河边散步。",
    tokenizer=tokenizer,
    prompt_audio="assets/prompt.wav",
    prompt_text="小偷却一点也不气馁，继续在抽屉里翻找。",
    seed=1024,
)
sf.write("cloned.wav", cloned.waveform.cpu().numpy(), cloned.sample_rate)
```

The Python API accepts a file path or a mono 24 kHz tensor for `prompt_audio`.

## Training
All three modes use the same `longcat-audiodit train` entry point. PEFT trains LoRA adapters while the base DiT, text encoder, and WavVAE stay frozen.

| Training mode | NAR (CFM) | AR (BCFM) |
| --- | --- | --- |
| DMD | [nar-dmd.json](configs/nar-dmd.json) | [ar-dmd.json](configs/ar-dmd.json) |
| NFT | [nar-nft.json](configs/nar-nft.json) | [ar-nft.json](configs/ar-nft.json) |
| DMDR | [nar-dmdr.json](configs/nar-dmdr.json) | [ar-dmdr.json](configs/ar-dmdr.json) |

The NAR examples use the public [LongCat-AudioDiT v1 1B checkpoint](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B) as `--base`. You can pass its Hugging Face ID or a downloaded directory. The loader uses the v1 checkpoint's text-encoder repository to obtain the tokenizer when the checkpoint directory does not include one. For AR, use a compatible BCFM checkpoint with the corresponding `ar-*.json` preset. NFT starts from a pretrained checkpoint. DMD and DMDR can also use a compatible NFT checkpoint as the teacher.

### Prepare the data

Create two UTF-8 files, with one entry per line and no sample IDs. Training draws the target text and reference audio independently from these pools.

`texts.txt` contains `text[|target_seconds]`.

```text
雨停以后，我们沿着河边散步。
The station is just across the bridge.|3.5
```

`prompts.txt` contains `audio_path|transcript[|prompt_seconds]`.

```text
assets/prompt.wav|小偷却一点也不气馁，继续在抽屉里翻找。
```

Audio paths are relative to `prompts.txt`. The optional prompt duration limits how much reference audio is read. In NAR training, an explicit target duration is used as given, within the model's total duration limit. If it is omitted, the model estimates duration from the target text and uses the prompt's speaking rate when available.

For text-only training, omit `--prompt-pool`. To train on fixed text and prompt pairs, use `--manifest` with rows in `uid|prompt_text|prompt_wav_path|target_text[|target_seconds]` format.

### DMD

The DMD preset needs the base model and training data. It trains a two-step student without reward models.

```bash
longcat-audiodit train --base meituan-longcat/LongCat-AudioDiT-1B \
  --config configs/nar-dmd.json --text-pool texts.txt --prompt-pool prompts.txt \
  --steps 1000 --output runs/nar-dmd
```

### Custom rewards

You can design your custom reward to train the model. All you need to do is write a factory that accepts `device` and returns a scorer. The scorer takes a [RewardBatch](src/longcat_audiodit/rewards.py) and returns one finite score per candidate in input order, with higher scores preferred. Add it to the preset's `reward` field as `module:function` with a `weight` and optional `kwargs`. Add more entries to combine rewards.

#### Example scorer for Chinese pinyin error rate

The [example scorer](src/longcat_audiodit/example_pinyin_reward.py) uses Paraformer-zh and awards `1.0` when the tone-number pinyin sequences match (`PER == 0`) and `0.0` otherwise. [Paraformer-zh](https://huggingface.co/funasr/paraformer-zh)

```bash
python -m pip install funasr pypinyin zhconv zhon cn2an
hf download funasr/paraformer-zh --local-dir models/paraformer-zh
```

Add the following entry to the `reward` field in your training config.

```json
{
  "pinyin_wer": {
    "factory": "longcat_audiodit.example_pinyin_reward:build_scorer",
    "weight": 1.0,
    "kwargs": {"model_dir": "models/paraformer-zh"}
  }
}
```

We also provide the [duration reward](src/longcat_audiodit/example_duration_reward.py) described in the paper as `longcat_audiodit.example_duration_reward:build_scorer`.

### NFT and DMDR

For example, use `configs/nar-nft.json` to train with NFT.

```bash
longcat-audiodit train --base meituan-longcat/LongCat-AudioDiT-1B \
  --config configs/nar-nft.json --text-pool texts.txt --prompt-pool prompts.txt \
  --steps 1000 --output runs/nar-nft
```

The DMDR preset runs DMD for the first 1,000 steps by default. It then adds NFT on the same two-step candidates. Set `training.nft_start_step` in the DMDR config to change when NFT starts.

### Multiple GPUs

On one machine, use `torchrun` with the same arguments and set `--nproc-per-node` to the number of GPUs. Each GPU processes its own prompts and candidates, and DDP synchronizes the LoRA gradients.

```bash
torchrun --standalone --nproc-per-node=2 -m longcat_audiodit.cli train \
  --base meituan-longcat/LongCat-AudioDiT-1B --config configs/nar-dmd.json \
  --text-pool texts.txt --prompt-pool prompts.txt --steps 1000 --output runs/nar-dmd-2gpu
```

### Resume and export

Each run writes one checkpoint at `--output` after completing the requested steps. Use a new output path for each run. Pass `--resume` in place of `--base` to restore model weights, optimizer state, EMA, and the saved training step. The checkpoint supplies the model and adapter settings. Settings under `training` in the new config override the saved values. Sampling starts fresh with the data and `--seed` supplied to this run. `--steps` counts additional training steps.

```bash
longcat-audiodit train --resume runs/nar-dmd --config configs/nar-dmd.json \
  --text-pool new-texts.txt --prompt-pool prompts.txt --steps 500 --output runs/nar-dmd-1500

longcat-audiodit export --checkpoint runs/nar-dmd-1500 --output models/nar-dmd
```

To continue DMD as DMDR, pass the DMD checkpoint to `--resume` and select the corresponding DMDR config, with your rewards set. The same command also resumes a DMDR checkpoint. Set `training.nft_start_step` to the saved step or earlier to use NFT on the first resumed update.

```bash
longcat-audiodit train --resume runs/nar-dmd --config configs/nar-dmdr.json \
  --text-pool texts.txt --prompt-pool prompts.txt --steps 500 --output runs/nar-dmdr
```

The export command merges the policy EMA, when available, into a standalone FP32 Hugging Face model. Pass the resulting model directory directly to `longcat-audiodit infer`.

### Best practice
+ **Training is fast**: DMD takes a few thousand step to converge, NFT works with hundurds steps.
+ **Implement your reward to guide the model**:  Although our experiments show that WER/CER can improve metrics, it has been reported that reward like WER/CER hurts the naturalness of synthetic speech. We encourage you to design your own reward set to generate speech you want.
+ **Decrease learning rate if gradient explodes**


## License

This repository, including both the model weights and the source code, is released under the MIT License.

Any contributions to this repository are licensed under the MIT License, unless otherwise stated. This license does not grant any rights to use Meituan trademarks or patents.

For details, see the [LICENSE](./LICENSE) file.

## Acknowledgements

We drew on and adapted portions of code from the following projects.

- [LongCat-AudioDiT](https://github.com/meituan-longcat/LongCat-AudioDiT)
  ([MIT](https://github.com/meituan-longcat/LongCat-AudioDiT/blob/main/LICENSE))
- [F5-TTS](https://github.com/SWivid/F5-TTS)
  ([MIT](https://github.com/SWivid/F5-TTS/blob/main/LICENSE))
- [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT)
  ([Apache 2.0](https://github.com/NVlabs/DiffusionNFT/blob/main/LICENSE))

## Contact
Please contact us at <a href="mailto:longcat-team@meituan.com">longcat-team@meituan.com</a> or open an issue if you have any questions.
