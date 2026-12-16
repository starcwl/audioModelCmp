# 2026-12-16 新增模型：Linux CPU 实测

以下是本项目本机运行的记录，不是作者榜单。目标说话人、文本判停、音频判停和全双工是不同任务，不排一个总榜。
处理器：AMD EPYC；同机有其他评测进程，单次 CPU 耗时和 RTF 是观察值，不是部署容量。

## 之前已测：Easy Turn / Smart Turn

参见 [音频判停实测](reference-run.md)：24 条公共普通话匹配样本上 Easy Turn 24/24，Smart Turn 21/24；Smart Turn 在 96 条公共样本上共 80/96。公开样本来自 Easy Turn 测试集，不能据此推断生产准确率。

## 目标说话人：VoxLock / nomo-pvad

一组不同话者的普通话源、独立的目标参考录音。各条件 4 秒，重叠档复用同一对源；这是控制实验，不是人群估计。

| 条件 | VoxLock INT8 指标 | CPU RTF | nomo-pvad 目标召回（0.7） | 非目标误触发（0.7） |
| --- | --- | ---: | ---: | ---: |
| silence | 输出 -120.0 dBFS（数值下限） | 0.968 | — | 0/25 |
| target_only | 目标电平变化 +0.53 dB | 0.886 | 3/25 | — |
| other_only | 旁人衰减 26.13 dB | 0.891 | — | 0/25 |
| overlap_-5dB | SI-SDR 改善 +13.58 dB | 0.893 | 1/25 | — |
| overlap_0dB | SI-SDR 改善 +9.78 dB | 0.849 | 13/25 | — |
| overlap_+5dB | SI-SDR 改善 +6.59 dB | 0.924 | 12/25 | — |

VoxLock 输出增强波形；nomo-pvad 输出目标活动分数。RTF 小于 1 才能跟上音频流；这里不含一次性声纹入组。nomo-pvad 真值按干净目标源每 160 ms 的能量阈值代理，不是人工帧标签。
nomo-pvad 默认阈值 0.7 下，本样本的仅目标召回反而低于等强度重叠，两组各 25 块均用官方 CLI 复核一致；不表示噪声通常有益，也不能只凭低误触发选用硬门槛。验证：[仅目标 CLI](verification/nomo_cli_target.log) · [等强度重叠 CLI](verification/nomo_cli_overlap.log)。
[VoxLock 逐块日志](verification/voxlock_frames.csv) · [nomo-pvad 逐块日志](verification/nomo_pvad_frames.csv) · [全部阈值及耗时](verification/speaker_summary.json)

## KE-SemanticVAD：只输入文本

官方测试集中先剔除 516 条外层标签与末尾标记不一致的行，再按语言和类别固定抽样 128 条；不是全量结果。另对项目的 25 条人工编写中文样例（去重、已知转写，无 ASR）计分。

| 数据 | 语言 | 应输出 | 判对 | 生成 P50 ms |
| --- | --- | --- | ---: | ---: |
| curated_transcript · long_end | 中文 | `<完成>` | 5/9 | 1692.5 |
| curated_transcript · short_end | 中文 | `<完成>` | 0/4 | 1890.7 |
| curated_transcript · complete_clause_pause | 中文 | `<未完>` | 3/3 | 1779.2 |
| curated_transcript · incomplete_pause | 中文 | `<未完>` | 9/9 | 1879.3 |
| official | en | `<完成>` | 15/16 | 1862.4 |
| official | en | `<打断>` | 16/16 | 2323.2 |
| official | en | `<未完>` | 16/16 | 1982.5 |
| official | en | `<附和>` | 16/16 | 2447.0 |
| official | 中文 | `<完成>` | 16/16 | 1947.5 |
| official | 中文 | `<打断>` | 16/16 | 2464.1 |
| official | 中文 | `<未完>` | 16/16 | 1974.2 |
| official | 中文 | `<附和>` | 15/16 | 2855.9 |

[逐样本预测](verification/ke_predictions.csv)（公开仓库只存 ID、标签和计时，不附上游转写）。计时是 CPU 生成，不包括 ASR；这里的文本打断/附和分类也不是全双工实测。

## RightNow Duplex：未运行权重

已验证接口、回放评分和报告路径（本地模拟服务），没有 CUDA，真实权重输出是 [SKIPPED](verification/rightnow_status.json)，不是零分。真实复测按 [GPU 设置](../extensions/duplex/README.md) 配置本地服务。
