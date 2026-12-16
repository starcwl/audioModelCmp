# Audio 模型实测报告

生成时间：2026-12-16T11:54:29；机器：Linux-7.0.0-57-generic-x86_64-with-glibc2.39；Python 3.12.3；CPU 核数 4。
本报告由 `scripts/bench.py` 从同目录 `*_results.json` 自动生成，数字为本次运行实测；逐样本原始输出见 `logs/*.log`。样本小（英文 JFK 11s + 中文 1 句），只作相对比较。

## VAD / 判停（真值语音段 [1.0,5.0]s、[6.5,10.5]s）

| 条件 | 模型 | F1 | 静音误触发率 | 起始误差(s) | 结束误差(s) | RTF | 检测到的语音段 |
|---|---|---|---|---|---|---|---|
| clean | SileroVAD | 0.756 | 0.0 | 0.312 | -0.42 | 0.0192 | [[1.31, 3.2], [4.32, 4.8], [6.53, 6.85], [7.9, 10.08]] |
| clean | TEN-VAD | 0.822 | 0.0 | 0.056 | -0.356 | 0.0217 | [[1.06, 3.33], [4.3, 4.93], [6.53, 6.99], [7.92, 10.14]] |
| clean | WebRTC-mode2 | 0.925 | 0.052 | 0.05 | 0.09 | 0.0049 | [[1.05, 3.96], [4.29, 5.07], [6.48, 10.59]] |
| clean | WebRTC-mode3 | 0.925 | 0.052 | 0.05 | 0.09 | 0.0002 | [[1.05, 3.96], [4.29, 5.07], [6.48, 10.59]] |
| clean | EnergyBaseline | 0.753 | 0.0 | 0.312 | -0.292 | 0.0003 | [[1.31, 3.14], [4.29, 4.99], [6.5, 6.82], [7.9, 10.21]] |
| white10dB | SileroVAD | 0.756 | 0.0 | 0.344 | -0.42 | 0.0101 | [[1.34, 3.17], [4.29, 4.77], [6.5, 6.88], [7.9, 10.08]] |
| white10dB | TEN-VAD | 0.875 | 0.459 | 0.344 | 0.38 | 0.011 | [[1.34, 6.21], [6.54, 10.88]] |
| white10dB | WebRTC-mode2 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| white10dB | WebRTC-mode3 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| white10dB | EnergyBaseline | 0.821 | 1.0 | -0.488 | 0.988 | 0.0002 | [[0.0, 11.49]] |
| white0dB | SileroVAD | 0.718 | 0.0 | 0.472 | -0.388 | 0.0314 | [[1.47, 3.1], [4.32, 4.74], [6.53, 6.88], [7.94, 10.11]] |
| white0dB | TEN-VAD | 0.819 | 0.693 | 0.36 | 0.988 | 0.0075 | [[0.1, 0.3], [1.36, 6.21], [6.54, 11.49]] |
| white0dB | WebRTC-mode2 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| white0dB | WebRTC-mode3 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| white0dB | EnergyBaseline | 0.821 | 1.0 | -0.488 | 0.988 | 0.0003 | [[0.0, 11.49]] |
| pink0dB | SileroVAD | 0.731 | 0.0 | 0.376 | -0.42 | 0.0169 | [[1.38, 3.1], [4.32, 4.74], [6.53, 6.88], [7.94, 10.08]] |
| pink0dB | TEN-VAD | 0.847 | 0.106 | 0.36 | 0.108 | 0.0067 | [[1.36, 3.66], [4.34, 5.25], [6.54, 7.17], [7.94, 10.61]] |
| pink0dB | WebRTC-mode2 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| pink0dB | WebRTC-mode3 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| pink0dB | EnergyBaseline | 0.821 | 1.0 | -0.488 | 0.988 | 0.0002 | [[0.0, 11.49]] |
| babble-6dB | SileroVAD | 0.65 | 0.642 | -0.488 | -0.42 | 0.0124 | [[0.19, 3.2], [4.32, 6.85], [7.9, 10.08]] |
| babble-6dB | TEN-VAD | 0.674 | 0.674 | -0.488 | -0.356 | 0.0068 | [[0.13, 1.01], [1.34, 3.22], [4.3, 7.02], [7.92, 10.14]] |
| babble-6dB | WebRTC-mode2 | 0.724 | 0.69 | -0.49 | -0.36 | 0.0002 | [[0.0, 3.96], [4.29, 6.99], [7.53, 10.14]] |
| babble-6dB | WebRTC-mode3 | 0.724 | 0.69 | -0.49 | -0.36 | 0.0002 | [[0.0, 3.96], [4.29, 6.99], [7.53, 10.14]] |
| babble-6dB | EnergyBaseline | 0.657 | 0.56 | -0.488 | -0.292 | 0.0003 | [[0.19, 3.14], [4.29, 6.82], [7.9, 10.21]] |

## 抗干扰 ASR

参考文本：`and so my fellow americans ask not what your country can do for you ask what you can do for your country`

波形 SNR（对齐+最优增益，dB）：{'white0': 2.98, 'white0_rnnoise': 9.0, 'white0_afftdn': 3.61, 'white-5': 1.14, 'white-5_rnnoise': 4.84}

### faster-whisper tiny（load 0.76s）

| 条件 | WER | RTF | 实际转写 |
|---|---|---|---|
| clean | 0.0 | 0.088 | And so my fellow Americans ask not what your country can do for you ask what you can do for your country. |
| white10 | 0.0 | 0.077 | And so my fellow Americans  ask not  what your country can do for you  ask what you can do for your country. |
| white5 | 0.182 | 0.075 | And so my fellow nerd,  and not watch your country can do for you  as what you can do for your country. |
| white0 | 0.182 | 0.065 | And so my fellow nurse, S.  Not what your country can do for you, S.  But you can do for your country. |
| white-5 | 0.636 | 0.081 | And so my soul on earth  And not  What's going to happen to you  And what you can do |
| pink0 | 0.227 | 0.071 | and so my fellow nurse, and not what your husband can do for you, and what you can do for your husband. |
| white0_rnnoise | 0.682 | 0.274 | And throw my soul on earth and stop!  Watch your fudging and do some news!  Ask for two, to do for your fudging! |
| white0_afftdn | 0.182 | 0.071 | And so my fellow nurse,  ass not  what your country can do for you  ass like you can do for your country |
| white-5_rnnoise | 0.909 | 0.084 | And go my soul and earth, and stop.  Watch the fudge, fudge, fudge, fudge, fudge, fudge, fudge, fudge, fudge, fudge, fudge. |

### faster-whisper base（load 0.97s）

| 条件 | WER | RTF | 实际转写 |
|---|---|---|---|
| clean | 0.0 | 0.125 | And so my fellow Americans ask not what your country can do for you,  ask what you can do for your country. |
| white10 | 0.0 | 0.12 | And so my fellow Americans, ask not what your country can do for you,  ask what you can do for your country. |
| white5 | 0.0 | 0.119 | And so my fellow Americans, ask not what your country can do for you,  ask what you can do for your country. |
| white0 | 0.091 | 0.114 | And so my fellow Americans,  As not,  What your country can do for you,  As what you can do for your country. |
| white-5 | 0.591 | 0.122 | And so my fellow nerds  And not  What about husband and groom to do?  And for you to do to your husband |
| pink0 | 0.091 | 0.132 | and so my fellow Americans,  and not what your country can do for you,  and what you can do for your country. |
| white0_rnnoise | 0.227 | 0.12 | And so my fellow nurse,  ask not what your searching can do to you,  ask what you can do to your search. |
| white0_afftdn | 0.136 | 0.117 | And so my fellow America  has not  what your country can do for you  has what you can do for your country |
| white-5_rnnoise | 0.773 | 0.11 | And so am I, so under, and not what those such things do to do, and such things do to look like. |

## SenseVoice-Small int8

英文参考：`and so my fellow americans ask not what your country can do for you ask what you can do for your country`

| 条件 | WER | RTF | 实际转写 |
|---|---|---|---|
| clean | 0.0 | 0.103 | AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR YOUR COUNTRY |
| white10 | 0.136 | 0.083 | AND SO MY FELLOW AMERICA AND NOT WHAT YOUR COUNTRY CAN DO FOR YOU AND WHAT YOU CAN DO FOR YOUR COUNTRY |
| white5 | 0.182 | 0.077 | AND SO MY FELOW AMERCA ASN NOT WHAT YOUR COUNTRY CAN DO FOR YOU AND WHAT YOU CAN DO FOR YOUR COUNTRY |
| white0 | 0.273 | 0.072 | AND SO MY SOLL AMEC AS NOT WHAT YOUR HUNTING CAN DO FOR YOU A WHAT YOU CAN DO FOR YOUR HUNTIN |
| white-5 | 0.409 | 0.097 | AND SO MY SON AS NOT WHAT YOR HUUSING CAN DO TO YOU AND WHAT YOU CAN DO TO YOUR PU |
| pink0 | 0.136 | 0.087 | AND SO MY FELLOW AMERICA AS NOT WHAT YOUR COUNTRY CAN DO FOR YOU AND WHAT YOU CAN DO FOR YOUR COUNTRY |
| white0_rnnoise | 0.318 | 0.078 | ND SO MY SOO ME AS NOT WHAT YOUR HUNCTING CAN DO FOR YOU ASD WHAT YOU CAN DO FOR YOUR HUNCTN |
| white0_afftdn | 0.273 | 0.106 | AND SO MY FOLLOW AMARCA AS NOT WHAT YOUR HUNTRY CAN DO FOR YOU AS WHAT YOU CAN DO FOR YOUR HUNTRY |
| zh_None | - | 0.126 | 放时间早上九点至下午五点 |
| zh_10 | - | 0.091 | 开饭时间早上九点至下午五点 |
| zh_0 | - | 0.104 | 开饭时间早上九点至下午十点 |

## Silero + CAM++ 说话人门控

注册音：JFK speech[8:11] 3.0s；健全性余弦：{'jfk0-4': 0.726, 'jfk4-8': 0.824, 'zh0-4': 0.07, 'en2_0-4': 0.013}

| 条件 | Silero 单独误触发/召回 | +门控(窗1.5s,阈0.3)误触发/召回/F1 | 目标余弦均值 | 背景余弦均值 |
|---|---|---|---|---|
| A_original_same_speaker_-6dB | 0.642 / 0.616 | 0.624 / 0.616 / 0.653 | 0.646 | 0.59 |
| B_diff_zh_-6dB | 0.495 / 0.612 | 0.0 / 0.544 / 0.705 | 0.457 | 0.133 |
| C_diff_en_-6dB | 0.404 / 0.608 | 0.046 / 0.544 / 0.696 | 0.494 | 0.18 |
| D_diff_zh_0dB | 0.495 / 0.612 | 0.0 / 0.544 / 0.705 | 0.445 | 0.123 |
| E_overlap_zh_-6dB | 0.174 / 0.944 | 0.0 / 0.0 / 0.0 | 0.066 | 0.107 |

## Qwen-Audio-Jev-Tiny

[jev] SKIPPED: weights not present (CC BY-NC-SA-4.0 non-commercial, ~1.85GB). Run WITH_JEV=1 make init and place Tiny weights per upstream README.

## Smart Turn v3.2 语义判停（P(complete)，阈值 0.5）

模型：pipecat-ai/smart-turn-v3.2-cpu.onnx (BSD-2-Clause)；加载 0.265s。注意：它不是 VAD，纯静音/噪声也会给高分（caveat 行），须在 VAD 检出语音轮次后的静音点调用。

| case | 音频(s) | 期望 | P(complete) | 判定 | 推理(ms) |
|---|---|---|---|---|---|
| en_complete_last8s | 8.0 | complete | 0.864268 | complete | 198.3 |
| en_truncated_first4s | 4.0 | incomplete | 0.182916 | incomplete | 279.9 |
| en_truncated_first8s | 8.0 | incomplete | 0.069167 | incomplete | 205.8 |
| en_complete_white10_last8s | 8.0 | complete | 0.971937 | complete | 210.7 |
| en_complete_white0_last8s | 8.0 | complete | 0.98232 | complete | 214.9 |
| en_complete_pink0_last8s | 8.0 | complete | 0.971937 | complete | 202.6 |
| zh_complete | 5.59 | complete | 0.970843 | complete | 219.8 |
| zh_truncated_first2s | 2.0 | incomplete | 0.606652 | complete | 286.0 |
| caveat_silence | 4.0 | n/a (not VAD) | 0.988465 | complete | 206.1 |
| caveat_noise_only | 4.0 | n/a (not VAD) | 0.938064 | complete | 292.7 |
