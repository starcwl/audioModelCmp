# Qwen-Audio-3.1-Jev-Tiny：固定音频片段判停

官方 HF 权重：`FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny@63057b786f90c0faf5a98ffaa285e05c9bb76a5d`。官方 SDK：`6eb215ad5501176fd09f134930cae2c1ba7bf938`。
CPU FP32、2 线程；Noul 原始 `P(说完)`，阈值 > 0.5，未用测试集选阈值。
公集与 Smart Turn 使用同一 96 条普通话，合成组与 Easy Turn 保持同一截断点。公开样本可能与训练数据重合，不是生产数据。
只听到切点为止。这里是固定片段分类，不是流式端点延迟、打断或语义生成。
推理批次总墙钟 280.7 秒（含权重加载和 SDK 开销）。逐条计算 P50/P95 排除第一条冷启动，不含外部转码、端到端等待或网络。

| 条件 | 标注 | 判对 | 判说完 | P50 CPU ms | P95 CPU ms | Brier |
|---|---|---:|---:|---:|---:|---:|
| clean | complete | 15/15 | 15 | 1740.0 | 1898.9 | 0.003 |
| clean | incomplete | 5/9 | 4 | 1541.0 | 1705.6 | 0.423 |
| pink_5dB | complete | 15/15 | 15 | 1747.0 | 2068.0 | 0.010 |
| pink_5dB | incomplete | 6/9 | 3 | 1419.0 | 1664.4 | 0.260 |
| public_zh | complete | 46/48 | 46 | 1765.0 | 2398.2 | 0.025 |
| public_zh | incomplete | 45/48 | 3 | 1752.0 | 2334.8 | 0.062 |

[逐条预测](verification/jev_paired.csv) · [官方 Noul 原始响应](verification/jev_raw_predictions.jsonl) · [运行信息](verification/jev_run_info.json)

概率很高也可能判错，下面列出最自信的 5 条误判。

| 样本 | 条件 | 标注 | 预测 | P(说完) |
|---|---|---|---|---:|
| incomplete_real_125 | public_zh | incomplete | complete | 0.9946 |
| p02_800 | clean | incomplete | complete | 0.9901 |
| p00_800 | clean | incomplete | complete | 0.9893 |
| p00_800 | pink_5dB | incomplete | complete | 0.9888 |
| incomplete_real_128 | public_zh | incomplete | complete | 0.9759 |

## 在同一批片段上对照

本次 Jev-Tiny 和公共集 Smart Turn 同批运行；Easy Turn 与合成组 Smart Turn 来自同一台机器的先前运行，按样本 ID、条件、标签与固定截断规则配对；Smart Turn 的内部输入限最后 8 秒。CPU：AMD EPYC 9V74 80-Core Processor。

| 数据 | 样本数 | Jev-Tiny 判对 | Smart Turn 判对 | Easy Turn 判对 |
|---|---:|---:|---:|---:|
| 公共普通话 | 96 | 91 | 80 | — |
| 公共普通话共同子集 | 24 | 23 | 21 | 24 |
| 干净合成 | 24 | 20 | 14 | 19 |
| 5 dB 加噪合成 | 24 | 21 | 17 | 19 |

这里比较的是固定片段的分类，不是三者的流式等待时间。权重许可证及复跑步骤见 [测试说明](../extensions/jev/README.md)。
