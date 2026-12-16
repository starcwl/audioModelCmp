# Audio 模型实测报告

生成时间：2026-12-16T12:08:43；机器：Linux-7.0.0-57-generic-x86_64-with-glibc2.39；Python 3.12.3；CPU 核数 4。
本报告由 `scripts/bench.py` 从同目录 `*_results.json` 自动生成，数字为本次运行实测；逐样本原始输出见 `logs/*.log`。样本小（英文 JFK 11s + 中文 1 句），只作相对比较。

## VAD / 判停（真值语音段 [1.0,5.0]s、[6.5,10.5]s）

| 条件 | 模型 | F1 | 静音误触发率 | 起始误差(s) | 结束误差(s) | RTF | 检测到的语音段 |
|---|---|---|---|---|---|---|---|
| clean | SileroVAD | 0.756 | 0.0 | 0.312 | -0.42 | 0.0167 | [[1.31, 3.2], [4.32, 4.8], [6.53, 6.85], [7.9, 10.08]] |
| clean | TEN-VAD | 0.822 | 0.0 | 0.056 | -0.356 | 0.0131 | [[1.06, 3.33], [4.3, 4.93], [6.53, 6.99], [7.92, 10.14]] |
| clean | WebRTC-mode2 | 0.925 | 0.052 | 0.05 | 0.09 | 0.004 | [[1.05, 3.96], [4.29, 5.07], [6.48, 10.59]] |
| clean | WebRTC-mode3 | 0.925 | 0.052 | 0.05 | 0.09 | 0.0002 | [[1.05, 3.96], [4.29, 5.07], [6.48, 10.59]] |
| clean | EnergyBaseline | 0.753 | 0.0 | 0.312 | -0.292 | 0.0003 | [[1.31, 3.14], [4.29, 4.99], [6.5, 6.82], [7.9, 10.21]] |
| white10dB | SileroVAD | 0.756 | 0.0 | 0.344 | -0.42 | 0.0062 | [[1.34, 3.17], [4.29, 4.77], [6.5, 6.88], [7.9, 10.08]] |
| white10dB | TEN-VAD | 0.875 | 0.459 | 0.344 | 0.38 | 0.0099 | [[1.34, 6.21], [6.54, 10.88]] |
| white10dB | WebRTC-mode2 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| white10dB | WebRTC-mode3 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| white10dB | EnergyBaseline | 0.821 | 1.0 | -0.488 | 0.988 | 0.0002 | [[0.0, 11.49]] |
| white0dB | SileroVAD | 0.718 | 0.0 | 0.472 | -0.388 | 0.01 | [[1.47, 3.1], [4.32, 4.74], [6.53, 6.88], [7.94, 10.11]] |
| white0dB | TEN-VAD | 0.819 | 0.693 | 0.36 | 0.988 | 0.0105 | [[0.1, 0.3], [1.36, 6.21], [6.54, 11.49]] |
| white0dB | WebRTC-mode2 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0003 | [[0.0, 11.49]] |
| white0dB | WebRTC-mode3 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0003 | [[0.0, 11.49]] |
| white0dB | EnergyBaseline | 0.821 | 1.0 | -0.488 | 0.988 | 0.0004 | [[0.0, 11.49]] |
| pink0dB | SileroVAD | 0.731 | 0.0 | 0.376 | -0.42 | 0.0124 | [[1.38, 3.1], [4.32, 4.74], [6.53, 6.88], [7.94, 10.08]] |
| pink0dB | TEN-VAD | 0.847 | 0.106 | 0.36 | 0.108 | 0.0108 | [[1.36, 3.66], [4.34, 5.25], [6.54, 7.17], [7.94, 10.61]] |
| pink0dB | WebRTC-mode2 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| pink0dB | WebRTC-mode3 | 0.822 | 1.0 | -0.49 | 0.99 | 0.0002 | [[0.0, 11.49]] |
| pink0dB | EnergyBaseline | 0.821 | 1.0 | -0.488 | 0.988 | 0.0003 | [[0.0, 11.49]] |
| babble-6dB | SileroVAD | 0.65 | 0.642 | -0.488 | -0.42 | 0.0129 | [[0.19, 3.2], [4.32, 6.85], [7.9, 10.08]] |
| babble-6dB | TEN-VAD | 0.674 | 0.674 | -0.488 | -0.356 | 0.0078 | [[0.13, 1.01], [1.34, 3.22], [4.3, 7.02], [7.92, 10.14]] |
| babble-6dB | WebRTC-mode2 | 0.724 | 0.69 | -0.49 | -0.36 | 0.0002 | [[0.0, 3.96], [4.29, 6.99], [7.53, 10.14]] |
| babble-6dB | WebRTC-mode3 | 0.724 | 0.69 | -0.49 | -0.36 | 0.0002 | [[0.0, 3.96], [4.29, 6.99], [7.53, 10.14]] |
| babble-6dB | EnergyBaseline | 0.657 | 0.56 | -0.488 | -0.292 | 0.0002 | [[0.19, 3.14], [4.29, 6.82], [7.9, 10.21]] |

## 抗干扰 ASR

参考文本：`and so my fellow americans ask not what your country can do for you ask what you can do for your country`

波形 SNR（对齐+最优增益，dB）：{'white0': 2.98, 'white0_rnnoise': 9.0, 'white0_afftdn': 3.61, 'white-5': 1.14, 'white-5_rnnoise': 4.84}

### faster-whisper tiny（load 0.73s）

| 条件 | WER | RTF | 实际转写 |
|---|---|---|---|
| clean | 0.0 | 0.1 | And so my fellow Americans ask not what your country can do for you ask what you can do for your country. |
| white10 | 0.0 | 0.1 | And so my fellow Americans  ask not  what your country can do for you  ask what you can do for your country. |
| white5 | 0.182 | 0.091 | And so my fellow nerd,  and not watch your country can do for you  as what you can do for your country. |
| white0 | 0.182 | 0.079 | And so my fellow nurse, S.  Not what your country can do for you, S.  But you can do for your country. |
| white-5 | 0.636 | 0.068 | And so my soul on earth  And not  What's going to happen to you  And what you can do |
| pink0 | 0.227 | 0.08 | and so my fellow nurse, and not what your husband can do for you, and what you can do for your husband. |
| white0_rnnoise | 0.455 | 0.12 | And so my fellow nurse,  asks not  what's your fudging fudging fudging news?  asks what you can do for your fudging. |
| white0_afftdn | 0.182 | 0.072 | And so my fellow nurse,  ass not  what your country can do for you  ass like you can do for your country |
| white-5_rnnoise | 0.909 | 0.087 | And go my soul and earth, and stop.  Watch the fudge, fudge, fudge, fudge, fudge, fudge, fudge, fudge, fudge, fudge, fudge. |

### faster-whisper base（load 1.23s）

| 条件 | WER | RTF | 实际转写 |
|---|---|---|---|
| clean | 0.0 | 0.125 | And so my fellow Americans ask not what your country can do for you,  ask what you can do for your country. |
| white10 | 0.0 | 0.119 | And so my fellow Americans, ask not what your country can do for you,  ask what you can do for your country. |
| white5 | 0.0 | 0.115 | And so my fellow Americans, ask not what your country can do for you,  ask what you can do for your country. |
| white0 | 0.091 | 0.119 | And so my fellow Americans,  As not,  What your country can do for you,  As what you can do for your country. |
| white-5 | 0.591 | 0.103 | And so my fellow nerds  And not  What about husband and groom to do?  And for you to do to your husband |
| pink0 | 0.091 | 0.115 | and so my fellow Americans,  and not what your country can do for you,  and what you can do for your country. |
| white0_rnnoise | 0.227 | 0.119 | And so my fellow nurse,  ask not what your searching can do to you,  ask what you can do to your search. |
| white0_afftdn | 0.136 | 0.128 | And so my fellow America  has not  what your country can do for you  has what you can do for your country |
| white-5_rnnoise | 0.773 | 0.111 | And so am I, so under, and not what those such things do to do, and such things do to look like. |

## SenseVoice-Small int8

英文参考：`and so my fellow americans ask not what your country can do for you ask what you can do for your country`

| 条件 | WER | RTF | 实际转写 |
|---|---|---|---|
| clean | 0.0 | 0.101 | AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR YOUR COUNTRY |
| white10 | 0.136 | 0.099 | AND SO MY FELLOW AMERICA AND NOT WHAT YOUR COUNTRY CAN DO FOR YOU AND WHAT YOU CAN DO FOR YOUR COUNTRY |
| white5 | 0.182 | 0.062 | AND SO MY FELOW AMERCA ASN NOT WHAT YOUR COUNTRY CAN DO FOR YOU AND WHAT YOU CAN DO FOR YOUR COUNTRY |
| white0 | 0.273 | 0.078 | AND SO MY SOLL AMEC AS NOT WHAT YOUR HUNTING CAN DO FOR YOU A WHAT YOU CAN DO FOR YOUR HUNTIN |
| white-5 | 0.409 | 0.088 | AND SO MY SON AS NOT WHAT YOR HUUSING CAN DO TO YOU AND WHAT YOU CAN DO TO YOUR PU |
| pink0 | 0.136 | 0.116 | AND SO MY FELLOW AMERICA AS NOT WHAT YOUR COUNTRY CAN DO FOR YOU AND WHAT YOU CAN DO FOR YOUR COUNTRY |
| white0_rnnoise | 0.318 | 0.071 | ND SO MY SOO ME AS NOT WHAT YOUR HUNCTING CAN DO FOR YOU ASD WHAT YOU CAN DO FOR YOUR HUNCTN |
| white0_afftdn | 0.273 | 0.061 | AND SO MY FOLLOW AMARCA AS NOT WHAT YOUR HUNTRY CAN DO FOR YOU AS WHAT YOU CAN DO FOR YOUR HUNTRY |
| zh_None | - | 0.068 | 放时间早上九点至下午五点 |
| zh_10 | - | 0.076 | 开饭时间早上九点至下午五点 |
| zh_0 | - | 0.073 | 开饭时间早上九点至下午十点 |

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

模型：pipecat-ai/smart-turn-v3.2-cpu.onnx (BSD-2-Clause)；加载 0.17s。注意：它不是 VAD，纯静音/噪声也会给高分（caveat 行），须在 VAD 检出语音轮次后的静音点调用。

| case | 音频(s) | 期望 | P(complete) | 判定 | 推理(ms) |
|---|---|---|---|---|---|
| en_complete_last8s | 8.0 | complete | 0.864268 | complete | 145.7 |
| en_truncated_first4s | 4.0 | incomplete | 0.182916 | incomplete | 196.3 |
| en_truncated_first8s | 8.0 | incomplete | 0.069167 | incomplete | 200.5 |
| en_complete_white10_last8s | 8.0 | complete | 0.971937 | complete | 198.5 |
| en_complete_white0_last8s | 8.0 | complete | 0.98232 | complete | 200.7 |
| en_complete_pink0_last8s | 8.0 | complete | 0.971937 | complete | 200.0 |
| zh_complete | 5.59 | complete | 0.970843 | complete | 199.0 |
| zh_truncated_first2s | 2.0 | incomplete | 0.606652 | complete | 197.7 |
| caveat_silence | 4.0 | n/a (not VAD) | 0.988465 | complete | 202.0 |
| caveat_noise_only | 4.0 | n/a (not VAD) | 0.938064 | complete | 121.1 |

## VoxLock 目标说话人提取（sherpa-onnx 内置 + 官方 ONNX int8）

模型：VoxLock enroll+chunk_int8 ONNX via sherpa-onnx OfflineSpeechDenoiser (Apache-2.0)；权重字节 {'enroll': 12476014, 'chunk_int8': 66608910}；注册音：JFK speech[8:11] 3.0s / zh[0:4] 4.0s (zh enroll from same recording as target: optimistic)。
中文参考（假设）：`开放时间早上九点至下午五点`，CER 按此算，原始转写一并列出。
4 线程 RTF（en_overlap_zh_-6dB）：0.652

| case | 指标 | 提取前 | 提取后 | RTF(1线程) | RMS in→out |
|---|---|---|---|---|---|
| en_clean_passthrough | WER | 0.0 | 0.0 | 0.489 | 0.201→0.2152 |
| en_overlap_zh_-6dB | WER | 0.182 | 0.091 | 0.488 | 0.226→0.2144 |
| en_overlap_zh_0dB | WER | 0.864 | 0.091 | 0.484 | 0.2861→0.209 |
| en_overlap_en2_-6dB | WER | 0.864 | 0.0 | 0.489 | 0.2245→0.2136 |
| en_overlap_en2_0dB | WER | 1.0 | 0.0 | 0.501 | 0.2838→0.2127 |
| zh_clean_passthrough | CER | 0.077 | 0.077 | 0.502 | 0.1321→0.1427 |
| zh_overlap_jfk_-6dB | CER | 0.154 | 0.077 | 0.512 | 0.1492→0.1425 |
| zh_overlap_jfk_0dB | CER | 0.154 | 0.077 | 0.515 | 0.189→0.1401 |
| zh_overlap_en2_-6dB | CER | 0.154 | 0.154 | 0.514 | 0.1466→0.1402 |
| background_only_zh_jfk_enroll | WER | 0.955 | 0.955 | 0.494 | 0.1332→0.1434 |
| background_only_en2_jfk_enroll | WER | 1.045 | 1.136 | 0.489 | 0.1725→0.0091 |
| background_only_zh_en2_enroll | WER | 1.0 | 1.0 | 0.48 | 0.1332→0.0097 |

提取前后实际转写：

- **en_clean_passthrough**（clean target only: distortion check）
  - 前：And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
  - 后：And so my fellow Americans ask not what your country can do for you,  ask what you can do for your country.
- **en_overlap_zh_-6dB**（JFK target + zh interferer overlapped）
  - 前：And so my fellow Merrick,  at 9.5.  What your country can do for you  at what you can do for your country.
  - 后：And so my fellow America asked not what your country can do for you  Ask what you can do for your country
- **en_overlap_zh_0dB**（JFK target + zh interferer equal level）
  - 前：And so my job is to find a job at 5.5.  And so my job is to find a job at 5.5.
  - 后：And so my fellow America asked not what your country can do for you,  ask what you can do for your country.
- **en_overlap_en2_-6dB**（JFK target + English interferer overlapped）
  - 前：And so my soul America.  The devil truth in God for the boy.  Ask and be tempted him that 15 pieces of history can do for you.  And what you can do for your country.
  - 后：And so my fellow Americans ask not what your country can do for you,  ask what you can do for your country.
- **en_overlap_en2_0dB**（JFK target + English interferer equal level）
  - 前：And so my travel teeth thin called for the boy and presented him with fifty pieces of glue  The travel teeth thin called for the boy
  - 后：And so my fellow Americans ask not what your country can do for you,  ask what you can do for your country.
- **zh_clean_passthrough**（clean zh target only: distortion check (enroll from same recording, optimistic)）
  - 前：放时间早上九点至下午五点
  - 后：放时间早上九点至下午五点
- **zh_overlap_jfk_-6dB**（zh target + JFK interferer overlapped）
  - 前：饭时间早上九点至下午五点
  - 后：放时间早上九点至下午五点
- **zh_overlap_jfk_0dB**（zh target + JFK interferer equal level）
  - 前：饭时间早上九点至下午五点
  - 后：放时间早上九点至下午五点
- **zh_overlap_en2_-6dB**（zh target + English interferer overlapped）
  - 前：饭时间早上九点至下午五点
  - 后：饭时间早上九点至下午五点
- **background_only_zh_jfk_enroll**（no target: leakage check, output should be near-silent）
  - 前：Time for breakfast at 9 o'clock.
  - 后：Time for breakfast at 9 o'clock, sleep at 5 o'clock.
- **background_only_en2_jfk_enroll**（no target, English bg: leakage check）
  - 前：The tribal chief thin called for the boy and presented him with fifty pieces of gold.  The tribal chief thin called for the boy.
  - 后：The driver's teeth and car part of the bus and presented him with some pieces of cool.  The driver's teeth and car part of the bus.
- **background_only_zh_en2_enroll**（no target, zh bg, en2 enrollment: pair-specificity check）
  - 前：Open the clock, find 9 o'clock, and sleep at 5 o'clock.
  - 后：5.

时间轴背景人声 -6dB（间隙非重叠）：Silero 单独 gap_fp=0.495 rec=0.612；VoxLock→Silero gap_fp=0.495 rec=0.616 F1=0.672 段=[[0.74, 3.2], [4.29, 6.85], [7.9, 10.08]]；CAM++ 门控参照：see pvad_results B_diff_zh_-6dB: gap_fp 0.0 / rec 0.544 (win1.5s thr0.3)
