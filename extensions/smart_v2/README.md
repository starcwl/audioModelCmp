# Smart Turn V2 与 V3.2 同输入对照

从项目根目录执行。沿用现有 `.venv` 和依赖，不改变默认测试阶段或 V3.2 权重。

```bash
.venv/bin/python extensions/smart_v2/evaluate.py --prepare
.venv/bin/python extensions/smart_v2/evaluate.py
.venv/bin/python -m unittest extensions.smart_v2.evaluate_test
```

测试使用现有 `public_manifest.json` 的 96 条真人普通话，每条分别测试干净和固定 5 dB 有色噪声。每个条件在同一台机器上实际运行 V2 和 V3.2，共 384 次计分推理。输出在独立 `runs/smart-v2-<UTC>/`，包含逐条预测、输入哈希、分歧、运行元数据和报告。

已执行结果见 [2026-12-17 M3 Pro 实测](../../docs/smart-v2-results/report.md)。报告及逐条结果已保存到仓库，不依赖被忽略的 `runs/` 目录。

## 固定来源

- V2 模型：`pipecat-ai/smart-turn-v2`，revision `3267e96b50db03fe030b9869eb35f849a5eea1fa`。权重、配置和预处理配置均校验 SHA-256。
- `model.py` 原样保留自 `pipecat-ai/smart-turn` commit `c1ae9edb12ac48f4bf1cb9220f36302f5e0e1be9`，附原 BSD 2-Clause 许可。
- V2 预处理按同一 commit 的 `inference.py`：16 kHz 单声道，归一化，右补零到 16 秒，传入 attention mask。直接使用 Processor 音频路径对应的 `Wav2Vec2FeatureExtractor`，不加载无关文本 tokenizer。
- V2 使用 FP32、CPU、单线程、batch 1、eager attention；加载若有缺失、多余或不匹配权重则失败。
- V3.2 使用现有 `models/smart.onnx`，校验项目固定哈希，沿用 `bench.smart` 的 8 秒左补零与 Whisper 特征。

## 限制

本测试是固定片段二分类，不运行 VAD，不测流式误切、打断或实际开口延迟。公开样本可能与训练数据重叠。两个版本后端和精度不同，耗时是当前部署配置的结果，不是严格架构速度比较。计时包含特征提取，不含音频解码、加噪和模型加载。预热各一次；交替两个模型的执行顺序。不足 8 秒的样本才会进入对照，避免截断范围不同。
