# Smart Turn V2 与 V3.2 同输入对照

从项目根目录执行。沿用现有 `.venv` 和依赖，不改变默认测试阶段或 V3.2 权重。

```bash
.venv/bin/python extensions/smart_v2/evaluate.py --prepare
.venv/bin/python extensions/smart_v2/evaluate.py
.venv/bin/python -m unittest extensions.smart_v2.evaluate_test
```

测试使用现有 `public_manifest.json` 的 96 条真人普通话，每条分别测试干净和固定 5 dB 有色噪声。每个条件在同一台机器上实际运行 V2 和 V3.2，共 384 次计分推理。输出在独立 `runs/smart-v2-<UTC>/`，包含逐条预测、输入哈希、分歧、运行元数据和报告。

已执行结果见 [2026-12-17 M3 Pro 实测](../../docs/smart-v2-results/report.md)。报告及逐条结果已保存到仓库，不依赖被忽略的 `runs/` 目录。

## 独立补充组：204 条

先用 `.venv/bin/python real.py --prepare` 准备原 96 条基线（如已缓存则跳过）。再运行：

```bash
.venv/bin/python extensions/smart_v2/evaluate.py --cohort remaining --prepare
.venv/bin/python extensions/smart_v2/evaluate.py --cohort remaining
```

补充组从同一固定版本的上游清单中排除基线的 96 个样本 ID，保留 102 条说完和 102 条未说完。音频与校验清单写入 `public/remaining/`，结果写入独立的 `runs/smart-v2-remaining-<UTC>/`。仍使用干净和 5 dB 加噪两种条件，共 816 次计分推理。补充组不改写或合并基线成绩。

见 [2026-12-18 补充组实测](../../docs/smart-v2-remaining-results/report.md)。两组音频的 SHA-256 不重叠，但部分说话人相同，因此不能把补充组当作说话人隔离的测试集。

## 固定来源

- V2 模型：`pipecat-ai/smart-turn-v2`，revision `3267e96b50db03fe030b9869eb35f849a5eea1fa`。权重、配置和预处理配置均校验 SHA-256。
- `model.py` 原样保留自 `pipecat-ai/smart-turn` commit `c1ae9edb12ac48f4bf1cb9220f36302f5e0e1be9`，附原 BSD 2-Clause 许可。
- V2 预处理按同一 commit 的 `inference.py`：16 kHz 单声道，归一化，右补零到 16 秒，传入 attention mask。直接使用 Processor 音频路径对应的 `Wav2Vec2FeatureExtractor`，不加载无关文本 tokenizer。
- V2 使用 FP32、CPU、单线程、batch 1、eager attention；加载若有缺失、多余或不匹配权重则失败。
- V3.2 使用现有 `models/smart.onnx`，校验项目固定哈希，沿用 `bench.smart` 的 8 秒左补零与 Whisper 特征。

## 流式误切对照

```bash
.venv/bin/python extensions/smart_v2/stream.py
.venv/bin/python -m unittest extensions.smart_v2.stream_test
```

运行结束后，可用 `.venv/bin/python extensions/smart_v2/audit.py runs/smart-stream-<UTC>` 从保存的 VAD、候选、模型分数和原音频独立重建首次触发，核对配对时点、因果前缀哈希和误切/漏判分类。

使用项目已有的 102 段合成音频及其固定噪声条件。每条音频仅运行一次 Silero，生成双方共用的候选表：32 ms 分帧，连续 3 帧 >=0.5 后激活；低于 0.35 计静音，224 ms 时首次候选，其后每 128 ms 重判。每个已执行候选均向两模型提供相同原始音频前缀，分别记录第一次 >0.5 的触发。即使一方已触发，仍继续配对评分，直到双方都有首次触发；后续候选只保存，不再推理。

报告分组列出未完表达误切率、按停顿长度的误切率、完整短句续说、真句末提前/漏判/正确触发等待和模型计算时间。输出在独立 `runs/smart-stream-<UTC>/`，包含完整 VAD、候选表、前缀哈希、分数、逐条结果、输入清单和运行元数据。原有测试与固定片段成绩不变。

这是因果回放，不是实时计算调度仿真。音频时轴等待不含计算或排队。V2 保持 16 秒右补零；V3.2 使用最后 8 秒，因此长音频的内部可见窗口可能不同，报告另记超过 8 秒的候选数。单一合成说话者不能代表真实用户。

已完成的 [2026-12-17 流式实测报告](../../docs/smart-stream-results/report.md)及完整逐候选记录保存在仓库中。

## 固定片段测试限制

本测试是固定片段二分类，不运行 VAD，不测流式误切、打断或实际开口延迟。公开样本可能与训练数据重叠。两个版本后端和精度不同，耗时是当前部署配置的结果，不是严格架构速度比较。计时包含特征提取，不含音频解码、加噪和模型加载。预热各一次；交替两个模型的执行顺序。不足 8 秒的样本才会进入对照，避免截断范围不同。
