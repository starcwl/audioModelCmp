# Qwen-Audio-3.1-Jev-Tiny：音频判停

用 [Qwen-Audio-Jev 官方 SDK](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/6eb215ad5501176fd09f134930cae2c1ba7bf938) 和 [原始 Tiny HF 权重](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)，不用量化社区权重。复用 [官方 Noul 完句提示](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/6eb215ad5501176fd09f134930cae2c1ba7bf938/examples/tasks/turn_completion)，以 `P(说完)>0.5` 为判停，不从测试集调阈值。输入音频和固定问题，没有 ASR、没有生成文本答案。

默认 `bash init.sh` 下载约 1.73 GiB 权重并校验 SHA-256，另建独立的 CPU 环境，避免将 Easy Turn 用的 Transformers 4.x 升级。Jev 评测支持 Linux x86_64 和 macOS arm64 / Python 3.12。初始化后 `bash test.sh` 一起跑，或单独：

```bash
bash test.sh --only jev_tiny
```

输出 `runs/<run>/jev-tiny/`：`report.md`、`predictions.csv`、`raw_predictions.jsonl` 和运行版本；内部保留 SDK 每条的计算日志。配对数据是：

- 公共真人普通话 **96 段**（48 说完、48 未完）：与项目 Smart Turn 同一组，前 12+12 条与 Easy Turn 公共子集匹配。
- 合成 **48 段**：干净和 5 dB 加噪各 24 段。9 段停在未完句停顿中，15 段切在真句末后约 320 ms；截断点与 Easy Turn 一样。加噪版复用语句，不能当独立大样本。
- 同音频与切点，不强制相同模型内部窗口：Smart Turn 使用末尾最多 8 秒并左填充；本批样本最长 7.51 秒，未因此丢弃历史。Jev-Tiny 使用传入的固定片段。
- 这不是实时逐帧判停、连续多轮或打断评测。逐条 CPU 时间来自加载后已常驻的推理 worker，不含网络或真实对话延迟。

本组不评估完整 **Jev 35B-A3B**。本组不依赖 vLLM 或 GPU。Tiny 的 pinned 模型卡/权重声明 **CC BY-NC-SA 4.0**；如考虑商业部署，应单独确认权重许可，不能按 SDK 的 MIT 许可证理解。

## 与 Easy Turn 对照：204 条补充组

在仓库根目录运行。先按 [补充组准备说明](../smart_v2/README.md#独立补充组204-条) 下载音频，并准备 Easy Turn 权重及 `.venv`。

```bash
bash extensions/jev/prepare.sh "$PWD"
out="runs/easy-jev-remaining-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
.venv/bin/python easy_eval.py --remaining "$out/easy.csv"
.cache/jev-venv/bin/python extensions/jev/evaluate.py --root . --out "$out/jev" --remaining --threads 4
.venv/bin/python extensions/jev/compare_remaining.py "$out" > "$out/report.md"
```

对原音和 `pink_5dB` 各跑 204 条。两模型复用此前 Smart Turn 测试的输入；报告脚本核对三方的 408 个 float32 PCM 哈希。Jev-Tiny 的补充组用 16 kHz 单声道浮点 WAV 传入官方 SDK，不对加噪信号二次量化。Easy Turn 保留原始标签；`backchannel`、`wait` 和 `unknown` 在本二分类测试中计为错误。原 96 条基线不变。

见 [2026-12-18 补充组实测报告](../../docs/easy-jev-remaining-results/report.md)。
