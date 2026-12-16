# RightNow Duplex v0：独立流式判停组

这不是一个小型 VAD 权重。[RightNow Duplex v0](https://huggingface.co/RightNowAI/duplex-v0)
的默认语音判停路径是 `judge`：约 240 ms 安静后，让 Step-Audio R1.1 回答用户是否说完。
独立的控制器在这个模式下只负责区分打断和附和；不能把其分类分数当作语音判停实测。
本组对照**同一服务**的 `judge` 和固定静音 `vad`，不覆盖打断、回声消除、连续多轮或答案质量。
上游模型卡的官方测试主要是英语；本组中文结果是跨语言压力测试，不是官方成绩。

## GPU 服务准备（可选组，不在 CPU 初始化时下载）

使用有 NVIDIA GPU、CUDA、Docker 与 NVIDIA Container Toolkit 的 Linux 主机。
上游模型完整下载约 67 GB（十进制，下载前另留解码器、镜像、缓存空间），CPU 机器不尝试启动。
能否运行取决于 GPU 可用显存、并发、上下文长度和解码器分配；未在本项目验证最小显存。
仅下载 mini 模型的 `token2wav/` 目录。上游源仓库和权重均需从官方取得：

```bash
hf download RightNowAI/duplex-v0 --revision 578bf707da5541e36c93994861966920c0b52aae \
  --exclude 'checkpoints/*' 'images/*' --local-dir ./duplex-v0
hf download stepfun-ai/Step-Audio-R1.1 --revision 8abb296c09123345b09de57dbc2830b6a12134b1 \
  --local-dir ./Step-Audio-R1.1
hf download stepfun-ai/Step-Audio-2-mini --revision e36fdd5d71e0ea22f09dd94bbab9bfc544ca1e36 \
  --include 'token2wav/*' --local-dir ./Step-Audio-2-mini
git clone https://github.com/stepfun-ai/Step-Audio2.git
git -C Step-Audio2 checkout --detach 76e272b56c3917a8d7188f18bbb5a65dfc8a0845
```

在独立的 GPU Python 环境中按 [上游 serving 指南](https://huggingface.co/RightNowAI/duplex-v0/blob/578bf707da5541e36c93994861966920c0b52aae/README.md)
装依赖并启动。以下两条运行在不同终端；都在下载目录下执行。只绑定回环地址。
`launch_vllm.sh` 是上游 GPU/Docker 命令，使用模型仓库提供的自定义代码；阅读后再运行。

```bash
cd duplex-v0
MODEL_DIR="$(realpath ../Step-Audio-R1.1)" bash serving/launch_vllm.sh
```

```bash
cd duplex-v0
python -m serving.server --reply-prefix '<tts_start>' --think-first \
  --judge-prompt v1 --judge-timeout-ms 1600 --vad-silence-ms 640 \
  --lead-in --lead-in-after-ms 1200 --lead-in-max-tokens 300 \
  --step-audio2-dir ../Step-Audio2 \
  --token2wav-dir ../Step-Audio-2-mini/token2wav \
  --prompt-wav assets/prompt_af_heart.wav
```

不加载可选 controller。也可透过 SSH 隧道把另一台受控 GPU 主机的回环端口转发到本机。
客户端可以用 `bash init.sh --lite`，不必下载其他大型本地模型。启动 GPU 服务后，通过测试入口单跑：

```bash
RIGHTNOW_WS_URL=ws://127.0.0.1:8765/ws \
RIGHTNOW_SERVER_REVISION=578bf707da5541e36c93994861966920c0b52aae \
RIGHTNOW_CASE_LIMIT=2 \
  bash test.sh --only rightnow_duplex
```

`RIGHTNOW_CASE_LIMIT=0` 是完整测试（默认）；2 仅验证流程。未配置服务时写出
`status.json` 并返回 77；配置后连接失败或服务返回错误会记录失败并返回非零。
上游握手不提供真实权重身份，`RIGHTNOW_SERVER_REVISION` 是服务端操作者声明，未自动认证。

## 样本和日志

- 102 段原项目普通话样本；若 FFmpeg 带 flite，另外生成英语 10 段（3 种文本，每种 480/800/1200 ms 停顿和 1 个真正句末）。英语样本是本地合成，不用于人口推断。缺少 flite 保留中文并在报告标记。
- 两种模式逐条实时发送同一 PCM：16 kHz、单声道、每 80 ms 一帧；以标注句末切齐，附同样长度的静音观测尾部（默认 6 s）。干净/加噪、句中暂停／最终结尾分开呈现。顺序串行，无负载饱和测试。
- `reply.start` 代表回复已放行；谨慎模式下可观察 `judge:finished` 与强制 `judge:timeout`；`JUDGE` 控制事件记录 yes/no/null，静默撤回不算误切。二进制到达时间衡量客户端收到第一段音频，不是播放器播放时间。记录服务器帧索引与客户端墙钟，不能把两者混报。内部计时有 80 ms 粒度。
- `rightnow_cases.csv`、`rightnow_events.jsonl`、`rightnow_summary.json`、`rightnow_report.md` 分别保存逐条分数、协议事件（不存生成回复文本或 PCM）、按条件汇总与人读报告；日志包括实际回放 PCM 校验值、超时、错误、提前出声和调度延迟。

## 当前验证

Linux CPU：生成 10 条英语和读取 102 条中文均通过；自写协议、评分和报告测试 4 项通过（假服务），
固定版本上游 `python -m tests.test_listen_think` 的 6 项模拟检查也通过。
**没有 CUDA，未跑 RightNow / Step-Audio 权重，不报模型效果。**
