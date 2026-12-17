# audioModelCmp — 开源 Audio 模型对比（抗干扰 / 轮次判停 / 全双工）

调研 + 本机实测的开源 audio 模型选型与可复现 benchmark。完整调研见
[`docs/research-and-ranking-2026-12-16.md`](docs/research-and-ranking-2026-12-16.md)；
实测报告见 [`results/report.md`](results/report.md)（由脚本从实测 JSON 自动生成，
逐样本原始输出在 `results/logs/*.log`）。

## 两条命令

```sh
make init   # 初始化：建 .venv、装依赖、下载全部模型权重与测试音频、生成加噪样本（幂等，已下载跳过）
make test   # 执行全部测试：VAD/判停、Smart Turn 语义判停、抗干扰 ASR、SenseVoice、CAM++ 门控、VoxLock 提取、Jev（若权重在）
              # 生成 results/report.md + results/*.json + results/logs/*.log
```

等价脚本：`./init.sh`、`./test.sh`。前置：ffmpeg、make（可选）；Python 与依赖由
[uv](https://docs.astral.sh/uv/) 管理（没装 uv 时 `make init` 会自动装到 `~/.local/bin`）。
单项测试：`uv run --locked --no-sync python scripts/bench.py vad|asr|sense|pvad|jev|turn|voxlock|report`。

### 依赖锁定（uv）

`pyproject.toml` 钉直接依赖版本（与实测环境一致），`uv.lock` 钉全部传递依赖的
版本与哈希。`make init` 用 `uv sync --locked` 严格模式建 `.venv`：不同机器下载
的是同一批锁定构建；`pyproject.toml` 改了而没重锁时直接报错、绝不静默改锁
（要升级依赖就手动 `uv lock` 并把两个文件一起提交）。`make test` 用
`uv run --locked --no-sync`，测试时不重解析、不偷偷装/升任何东西。

平台覆盖（由原生包 wheel 决定，瓶颈是 onnxruntime / ctranslate2）：
**Linux glibc ≥ 2.28（Ubuntu 22.04+、Debian 12+、RHEL 9+）、x86_64 或 aarch64、
Python 3.12–3.13**（`requires-python = ">=3.12,<3.14"`，numpy 2.5.5 要求 ≥3.12）。
musl/Alpine、armv7l、glibc < 2.28 无对应 wheel，`uv sync --locked` 会明确报
无解/无 wheel 并退出，不会装出一套半残环境；这类平台需换 glibc 发行版或容器。

Jev 权重约 1.85GB 且**非商业协议**，默认不下载；需要时 `WITH_JEV=1 make init`
后按上游 README 把 Tiny 权重放到 `models/jev-repo/checkpoints/jev-tiny`，再 `make test`。

## 结论摘要（三榜）

- **判停/轮次**：① Silero VAD + Smart Turn v3.2（已实测：完整句 P 0.86–0.98、截断句 0.07–0.18、加噪不敏感；有注册音、怕背景人误触发时再加 CAM++ 门控）
  ② FireRedVAD（纸面）③ TEN VAD ④ FSMN-VAD ⑤ LiveKit Turn Detector ⑥ WebRTC VAD。
  实测：Silero 白/粉噪 0dB 静音误触发率仍为 0；WebRTC 10dB 白噪即全段误报；
  背景人声 −6dB 三家 VAD 误触发 0.64–0.69，CAM++ 门控把异说话人情形降到 0–0.046。
- **抗干扰**：① faster-whisper base（实测 5dB WER 0、0dB 0.091）② SenseVoice-Small
  （−5dB 反超、中文+情感标签）③ **VoxLock 目标说话人提取（已实测，见下）**——重叠人声专科：
  英文目标被中/英干扰 0dB 全重叠时 WER 0.86–1.0→0–0.091，中文目标 CER 0.154→0.077；
  但纯背景抑制不可靠（见下），不能替代 CAM++ 门控管触发。④ Paraformer/FireRedASR（纸面）
  ⑤ DeepFilterNet3/MossFormer2（纸面）⑥ RNNoise——波形 SNR +6dB 但三家 ASR 的 WER 全变差：
  **增强只进人耳链路，不进 ASR 链路**（VoxLock 是提取目标人声，例外，实测喂 ASR 有效）。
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
pyproject.toml / uv.lock       uv 锁定依赖（直接依赖版本 + 全部传递依赖版本与哈希）
scripts/init_env.py            下载权重+音频、生成测试样本（幂等、失败明确报错）
scripts/bench.py               全部测试与报告生成（vad/asr/sense/pvad/jev/turn/voxlock/report）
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
- **VoxLock**（Apache-2.0，目标说话人提取，enroll+chunk_int8 ONNX 约 79MB）：**已实测并接入 bench**
  （`voxlock` 子命令，init 自动下载，经 sherpa-onnx 内置 denoiser 跑官方权重，未运行其 pip wheel）。
  重叠提取强（见抗干扰榜③）；干净直通无失真（WER/CER 不变）；中文目标可用（CER 0.154→0.077，
  注册音取自同一录音、偏乐观）；单线程 RTF 约 0.48–0.50，4 线程反而更慢（0.68）。
  短板：纯背景抑制配对依赖——英文背景 RMS 压掉约 95%，但中文背景+JFK 注册音时完全不压
  （RMS 0.133→0.143），时间轴间隙误触发 0.495 与 Silero 单独相同，远不如 CAM++ 门控的 0.0；
  且压过的残余仍能被 Whisper 转出。结论：**管重叠分离，不管触发**，与 CAM++ 门控互补。详见 docs §4.7。
- **nomo-pvad**（涂鸦，Apache-2.0，中英个性化 VAD）：torch 重依赖+须注册 ≥10s，纸面未实测。
- **KE-SemanticVAD**（中文文本语义裁判，非音频模型，988MB）：须自备 ASR，纸面未实测；模型卡标 Apache-2.0 但无 LICENSE 文件。
- **RightNow Duplex 小权重**：encoder+controller 可脱离底座单独跑（代码核实），英文、CPU 实时性未测；完整系统仍需 GPU，全双工榜第 6 不变。
