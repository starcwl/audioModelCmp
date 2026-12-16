# audioModelCmp — 开源 Audio 模型对比（抗干扰 / 轮次判停 / 全双工）

调研 + 本机实测的开源 audio 模型选型与可复现 benchmark。完整调研见
[`docs/research-and-ranking-2026-12-16.md`](docs/research-and-ranking-2026-12-16.md)；
实测报告见 [`results/report.md`](results/report.md)（由脚本从实测 JSON 自动生成，
逐样本原始输出在 `results/logs/*.log`）。

## 两条命令

```sh
make init   # 初始化：建 .venv、装依赖、下载全部模型权重与测试音频、生成加噪样本（幂等，已下载跳过）
make test   # 执行全部测试：VAD/判停、Smart Turn 语义判停、抗干扰 ASR、SenseVoice、CAM++ 门控、Jev（若权重在）
              # 生成 results/report.md + results/*.json + results/logs/*.log
```

等价脚本：`./init.sh`、`./test.sh`。前置：Python 3.10+、ffmpeg、make（可选）。
单项测试：`.venv/bin/python scripts/bench.py vad|asr|sense|pvad|jev|turn|report`。

Jev 权重约 1.85GB 且**非商业协议**，默认不下载；需要时 `WITH_JEV=1 make init`
后按上游 README 把 Tiny 权重放到 `models/jev-repo/checkpoints/jev-tiny`，再 `make test`。

## 结论摘要（三榜）

- **判停/轮次**：① Silero VAD + Smart Turn v3.2（已实测：完整句 P 0.86–0.98、截断句 0.07–0.18、加噪不敏感；有注册音、怕背景人误触发时再加 CAM++ 门控）
  ② FireRedVAD（纸面）③ TEN VAD ④ FSMN-VAD ⑤ LiveKit Turn Detector ⑥ WebRTC VAD。
  实测：Silero 白/粉噪 0dB 静音误触发率仍为 0；WebRTC 10dB 白噪即全段误报；
  背景人声 −6dB 三家 VAD 误触发 0.64–0.69，CAM++ 门控把异说话人情形降到 0–0.046。
- **抗干扰**：① faster-whisper base（实测 5dB WER 0、0dB 0.091）② SenseVoice-Small
  （−5dB 反超、中文+情感标签）③ Paraformer/FireRedASR（纸面）④ DeepFilterNet3/MossFormer2（纸面）
  ⑤ RNNoise——波形 SNR +6dB 但三家 ASR 的 WER 全变差：**增强只进人耳链路，不进 ASR 链路**。
- **全双工**（全纸面，本机无 GPU 未实测）：① MiniCPM-o 4.5 ② Moshi ③ Freeze-Omni
  ④ Qwen3-Omni/Step-Audio 2/Kimi-Audio（强轮次式）⑥ RightNow Duplex v0（系统层，架构参考）。
- **榜外特别项 Qwen-Audio-Jev-Tiny**：片段级语音判断抗噪极强（实测白噪 −5dB 概率 0.9921、
  纯噪声 0.00068），但权重非商业 + CPU 单次约 30s 级延迟，只适合研究/内部评估的语义裁判层。

## 协议警告

- **TEN VAD**：Apache-2.0 + Agora 附加条件（**禁竞业**），商用前必须核对。
- **Qwen-Audio-Jev**：代码 MIT、**权重 CC BY-NC-SA-4.0（非商业）**。
- 其余实测模型：Silero MIT、faster-whisper MIT、SenseVoice/FunASR MIT、
  CAM++（3D-Speaker）Apache-2.0、RNNoise BSD-3、WebRTC BSD 风格。商用前逐个核对权重 LICENSE。

## 目录结构

```
Makefile / init.sh / test.sh   两条命令入口
requirements.txt               锁定依赖版本
scripts/init_env.py            下载权重+音频、生成测试样本（幂等、失败明确报错）
scripts/bench.py               全部测试与报告生成（vad/asr/sense/pvad/jev/turn/report）
docs/                          调研与排名全文
results/report.md              实测报告（自动生成，含转写原文/检测段/Jev 概率）
results/*.json                 原始数据
results/logs/*.log             每模型一份日志（命令口径、耗时、逐样本原始输出）
models/ data/ .venv/           init 生成，不入库（.gitignore）
```

## 测试口径

英文 JFK 演讲 11s（参考文本已知）+ 中文 SenseVoice 测试句 5.6s；
VAD 时间轴 1.0s 静音+语音[0–4s]+1.5s 静音+语音[4–8s]+1.0s 静音，
条件含干净/白噪 10dB/白噪 0dB/粉噪 0dB/背景人声 −6dB；
ASR 条件 SNR ∞/10/5/0/−5dB + 粉噪 0dB + RNNoise/afftdn 增强对比。
样本小，数字只作相对比较，不能当基准分数引用。

## 2026-12-16 追加评估六项目（详见 docs §4.6）

- **Smart Turn v3.2**：已实测并接入 bench（`turn` 子命令，init 自动下载 8.7MB ONNX，BSD-2）。
- **Easy-Turn**（Apache-2.0，中文四状态判停+ASR）：3.45GB pickle、官方 GPU 路径，纸面未实测。
- **VoxLock**（Apache-2.0，免注册目标说话人提取，ONNX 约 74MiB）：探针被安全检查拦截待批准，纸面未实测；英文训练、中文无数据。
- **nomo-pvad**（涂鸦，Apache-2.0，中英个性化 VAD）：torch 重依赖+须注册 ≥10s，纸面未实测。
- **KE-SemanticVAD**（中文文本语义裁判，非音频模型，988MB）：须自备 ASR，纸面未实测；模型卡标 Apache-2.0 但无 LICENSE 文件。
- **RightNow Duplex 小权重**：encoder+controller 可脱离底座单独跑（代码核实），英文、CPU 实时性未测；完整系统仍需 GPU，全双工榜第 6 不变。
