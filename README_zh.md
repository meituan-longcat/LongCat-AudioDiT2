# LongCat-AudioDiT2

**面向自回归与非自回归扩散语音合成的统一后训练框架**

<div align="center">
  <img src="assets/LongCat-AudioDiT.svg" width="45%" alt="LongCat-AudioDiT2 标志" />
</div>

<hr />

<div align="center">
  <a href="https://arxiv.org/abs/2612.16022"><img alt="论文" src="https://img.shields.io/badge/arXiv-2612.16022-b31b1b" /></a>
  <a href="https://github.com/meituan-longcat/LongCat-AudioDiT2"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-LongCatAudioDiT2-a4b5d5?logo=github&amp;logoColor=white" /></a>
  <a href="./README.md"><img src="https://img.shields.io/badge/README-English-0075ca" alt="English" /></a>
</div>

<div align="center">
  <a href="https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B"><img alt="Hugging Face NAR 3.5B" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-NAR%203.5B-ffc107" /></a>
  <a href="https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B"><img alt="Hugging Face AR 2.5B" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-AR%202.5B-ffc107" /></a>
</div>

<div align="center">
  <a href="./assets/wechat_official_accounts.jpg"><img alt="微信公众号" src="https://img.shields.io/badge/WeChat-LongCat-brightgreen?logo=wechat&amp;logoColor=white" /></a>
  <a href="https://x.com/Meituan_LongCat"><img alt="Twitter (X)" src="https://img.shields.io/badge/Twitter-LongCat-555555?logo=x&amp;logoColor=white" /></a>
  <a href="./LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/License-MIT-f5de53" /></a>
</div>

## 项目介绍

LongCat-AudioDiT2 在 [LongCat-AudioDiT](https://github.com/meituan-longcat/LongCat-AudioDiT) 的基础上引入了块自回归模型，并为自回归（AR）和非自回归（NAR）扩散语音合成提供统一的后训练框架。该框架结合少步蒸馏与强化学习。

我们发布了兼容 Hugging Face 格式的模型权重、统一的推理 API，以及基于 PEFT LoRA 的后训练代码。负样本感知微调（NFT）利用语音奖励改善生成效果。分布匹配蒸馏（DMD）将教师模型蒸馏为少步生成器。DMDR 在同一次训练中结合 DMD 和 NFT。

实验表明，简单的语音奖励可以提高鲁棒性和语音质量，少步蒸馏可将推理速度提升至原来的 7–20 倍。在蒸馏过程中加入强化学习可以减轻性能损失，整个后训练流程无需配对的文本与语音作为监督。消融实验显示，先对教师模型进行强化学习再蒸馏，收益更大，表明教师模型的质量是蒸馏效果的主要瓶颈。

![LongCat-AudioDiT2 架构图，展示如何将 DMD 和 diffusionNFT 联合用于 NAR 和 AR 模型的后训练](assets/architecture.png)


## Seed 基准评测结果

| 模型 | ZH CER (%) ↓ | ZH SIM ↑ | EN WER (%) ↓ | EN SIM ↑ | ZH-Hard CER (%) ↓ | ZH-Hard SIM ↑ |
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
| **预训练** | | | | | | |
| LongCat-AudioDiT-NAR-3.5B-16step | 1.11 | **0.822** | 1.52 | 0.807 | 6.18 | 0.801 |
| LongCat-AudioDiT2-AR-2.5B-16step | 1.36 | 0.809 | 2.34 | 0.779 | 7.04 | 0.788 |
| **强化学习（NFT）** | | | | | | |
| LongCat-AudioDiT2-NAR-3.5B-NFT | 1.08 | **0.822** | 1.31 | **0.808** | 5.01 | 0.798 |
| LongCat-AudioDiT2-AR-2.5B-NFT | 1.23 | 0.811 | 1.76 | 0.786 | 6.41 | 0.786 |
| **强化学习与蒸馏（DMDR）** | | | | | | |
| LongCat-AudioDiT2-AR-2.5B-2step-dmdr | 1.13 | 0.756 | 1.58 | 0.701 | 7.02 | 0.727 |
| LongCat-AudioDiT2-NAR-3.5B-2step-dmdr | 1.29 | 0.793 | 1.31 | 0.735 | **4.72** | 0.761 |

### 推理速度

RTFx 在 Seed-ZH 上使用单张 NVIDIA H800 测得。评测后训练模型时，LoRA 适配器保持挂载。

| 模型 | RTFx ↑ |
| --- | ---: |
| F5-TTS | 7.49 |
| ZipVoice | 8.36 |
| Qwen3-TTS | 0.89 |
| VoxCPM2 | 2.50 |
| LongCat-AudioDiT2-AR-2.5B-2step-dmdr | 11.46 |
| LongCat-AudioDiT2-NAR-3.5B-2step-dmdr | **33.62** |

## 安装

请使用 Python 3.10 或更高版本。下文的示例使用 CUDA。请在包含 `pyproject.toml` 和 `configs/` 的仓库根目录运行命令。

```bash
# Inference
python -m pip install .

# Training with PEFT
python -m pip install '.[train]'
```

## 推理

### 命令行

将 `--model` 设为 [NAR](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-NAR-3.5B) 或 [AR](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B) 的 Hugging Face 仓库 ID，再用 `--subfolder` 选择 `nft` 或 `dmdr`。输出为 24 kHz 单声道音频。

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

如果已经下载权重，将本地的 `nft/` 或 `dmdr/` 目录直接传给 `--model` 即可。

语音克隆示例使用仓库自带的[参考音频](assets/prompt.wav)及其转写。要运行批量推理，请将下面两行保存为仓库根目录下的 `meta.lst`。列表采用 SeedTTS 格式 `uid|prompt_text|prompt_wav_path|gen_text`。相对音频路径以列表文件所在目录为基准。纯文本合成时，将参考音频和转写对应的两个字段留空。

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

Python API 的 `prompt_audio` 支持文件路径或 24 kHz 单声道音频张量。

## 训练

三种训练模式使用统一的 `longcat-audiodit train` 入口。PEFT 负责训练 LoRA 适配器，基座 DiT、文本编码器和 WavVAE 保持冻结。

| 训练模式 | NAR（CFM） | AR（BCFM） |
| --- | --- | --- |
| DMD | [nar-dmd.json](configs/nar-dmd.json) | [ar-dmd.json](configs/ar-dmd.json) |
| NFT | [nar-nft.json](configs/nar-nft.json) | [ar-nft.json](configs/ar-nft.json) |
| DMDR | [nar-dmdr.json](configs/nar-dmdr.json) | [ar-dmdr.json](configs/ar-dmdr.json) |

NAR 示例使用公开的 [LongCat-AudioDiT v1 1B 权重](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B)作为 `--base`，可传 Hugging Face 仓库 ID 或已下载的本地目录。如果 v1 checkpoint 中缺少 tokenizer，加载器会从其文本编码器仓库获取。AR 训练请使用兼容的 BCFM checkpoint，搭配对应的 `ar-*.json` 预设。NFT 从预训练 checkpoint 开始，DMD 和 DMDR 也可以用兼容的 NFT checkpoint 作为教师模型。

### 准备数据

准备两个 UTF-8 文件，每行一条记录，无需填写样本 ID。训练时从两个文件中独立抽取目标文本和参考音频。

`texts.txt` 的格式为 `text[|target_seconds]`。

```text
雨停以后，我们沿着河边散步。
The station is just across the bridge.|3.5
```

`prompts.txt` 的格式为 `audio_path|transcript[|prompt_seconds]`。

```text
assets/prompt.wav|小偷却一点也不气馁，继续在抽屉里翻找。
```

相对音频路径以 `prompts.txt` 所在目录为基准。可选的参考音频时长用于限制读取长度。NAR 训练时，若指定目标时长，会在模型总时长限制内直接使用该值。省略时则根据目标文本估算时长，并在有参考音频时用其中的语速校正。

纯文本训练可省略 `--prompt-pool`。若要用固定的文本和参考音频配对训练，请传入 `--manifest`，每行格式为 `uid|prompt_text|prompt_wav_path|target_text[|target_seconds]`。

### DMD

DMD 预设使用基座模型和训练数据来训练两步学生模型，无需奖励模型。

```bash
longcat-audiodit train --base meituan-longcat/LongCat-AudioDiT-1B \
  --config configs/nar-dmd.json --text-pool texts.txt --prompt-pool prompts.txt \
  --steps 1000 --output runs/nar-dmd
```

### 自定义奖励

自定义奖励时，编写一个接收 `device` 并返回评分器的工厂函数。评分器接收 [RewardBatch](src/longcat_audiodit/rewards.py)，按输入顺序为每条候选音频返回一个有限分数，分数越高越好。在预设的 `reward` 字段中，以 `module:function` 指定工厂函数，并设置 `weight` 和可选的 `kwargs`。添加多条配置即可组合多个奖励。

#### 中文拼音错误率示例

[示例评分器](src/longcat_audiodit/example_pinyin_reward.py)使用 Paraformer-zh。当带声调数字的拼音序列完全匹配时（`PER == 0`），返回 `1.0`，其余情况返回 `0.0`。 [Paraformer-zh](https://huggingface.co/funasr/paraformer-zh)

```bash
python -m pip install funasr pypinyin zhconv zhon cn2an
hf download funasr/paraformer-zh --local-dir models/paraformer-zh
```

将下面这项加入训练配置的 `reward` 字段。

```json
{
  "pinyin_wer": {
    "factory": "longcat_audiodit.example_pinyin_reward:build_scorer",
    "weight": 1.0,
    "kwargs": {"model_dir": "models/paraformer-zh"}
  }
}
```

仓库也提供了论文中的[时长奖励](src/longcat_audiodit/example_duration_reward.py)，工厂函数为 `longcat_audiodit.example_duration_reward:build_scorer`。

### NFT 与 DMDR

以下示例使用 `configs/nar-nft.json` 训练 NFT。

```bash
longcat-audiodit train --base meituan-longcat/LongCat-AudioDiT-1B \
  --config configs/nar-nft.json --text-pool texts.txt --prompt-pool prompts.txt \
  --steps 1000 --output runs/nar-nft
```

DMDR 预设默认在前 1,000 步只运行 DMD，之后在同一批两步生成的候选音频上加入 NFT。可以在 DMDR 配置中通过 `training.nft_start_step` 调整 NFT 的起始步数。

### 单机多卡

单机多卡训练用 `torchrun` 启动，沿用相同的训练参数，并将 `--nproc-per-node` 设为 GPU 数量。各张卡分别处理自己的参考音频和候选样本，由 DDP 同步 LoRA 梯度。

```bash
torchrun --standalone --nproc-per-node=2 -m longcat_audiodit.cli train \
  --base meituan-longcat/LongCat-AudioDiT-1B --config configs/nar-dmd.json \
  --text-pool texts.txt --prompt-pool prompts.txt --steps 1000 --output runs/nar-dmd-2gpu
```

### 续训与导出

训练完成指定步数后，会在 `--output` 保存一份 checkpoint。每次运行请使用新的输出路径。续训时用 `--resume` 代替 `--base`，恢复模型权重、优化器状态、EMA 和已保存的训练步数。模型和适配器设置来自 checkpoint，新配置的 `training` 字段会覆盖已保存的训练参数。数据采样按本轮传入的数据和 `--seed` 重新开始。`--steps` 指本轮要继续训练的步数。

```bash
longcat-audiodit train --resume runs/nar-dmd --config configs/nar-dmd.json \
  --text-pool new-texts.txt --prompt-pool prompts.txt --steps 500 --output runs/nar-dmd-1500

longcat-audiodit export --checkpoint runs/nar-dmd-1500 --output models/nar-dmd
```

要从 DMD 切换到 DMDR，将 DMD checkpoint 传给 `--resume`，并使用已设置奖励的对应 DMDR 配置。同一命令也支持从 DMDR checkpoint 续训。要在续训的第一步启用 NFT，将 `training.nft_start_step` 设为 checkpoint 已保存的步数或更早。

```bash
longcat-audiodit train --resume runs/nar-dmd --config configs/nar-dmdr.json \
  --text-pool texts.txt --prompt-pool prompts.txt --steps 500 --output runs/nar-dmdr
```

导出时会优先使用策略模型的 EMA 权重进行合并，得到独立的 FP32 Hugging Face 模型。可将导出的目录直接传给 `longcat-audiodit infer`。

### 训练建议

- DMD 通常需要几千步收敛，NFT 训练几百步即可看到效果。
- 在我们的实验中，WER/CER 奖励可以改善指标。也有工作报告这类奖励可能影响合成语音的自然度，可根据实际目标设计奖励组合。
- 如果出现梯度爆炸，请降低学习率。


## 许可证

本项目的模型权重和源代码以 MIT 许可证发布。

除非另有说明，对本仓库的贡献均采用 MIT 许可证。该许可证不授予使用美团商标或专利的权利。

完整条款见 [LICENSE](./LICENSE)。

## 致谢

我们参考并改写了以下项目的部分代码。

- [LongCat-AudioDiT](https://github.com/meituan-longcat/LongCat-AudioDiT)
  ([MIT](https://github.com/meituan-longcat/LongCat-AudioDiT/blob/main/LICENSE))
- [F5-TTS](https://github.com/SWivid/F5-TTS)
  ([MIT](https://github.com/SWivid/F5-TTS/blob/main/LICENSE))
- [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT)
  ([Apache 2.0](https://github.com/NVlabs/DiffusionNFT/blob/main/LICENSE))

## 联系方式

如有问题，欢迎提交 GitHub Issue，或发送邮件至 <a href="mailto:longcat-team@meituan.com">longcat-team@meituan.com</a>。
