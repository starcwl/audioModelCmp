# audioModelCmp：中文语音判停复测

比较实际执行过的模型，不引用作者成绩冒充本地测试。音频判停、文本完句、目标说话人处理和全双工各自出报告，不做混合排行榜。

## 两条命令

在 **Linux x86-64（glibc 2.28+）、CPU** 上：

```bash
bash init.sh
bash test.sh
```

- `init.sh` 用 uv 锁定 Python **3.12.16**、ONNX Runtime **1.26.0**、sherpa-onnx **2.0.3** 和传递依赖。Jev-Tiny 用独立锁文件，避免和 Easy Turn 的 Transformers 版本冲突。两个锁都固定 CPU wheels 的来源与哈希，不会因机器的 pip 镜像不同而换版本。缺包会停止并报错；不要在目标机重新生成锁来绕过错误。
- 本机路径仍使用系统的 FFmpeg 等工具。Debian/Ubuntu 上缺依赖时会用 apt 补齐（非 root 需 sudo）；可用 `AUDIOCMP_NO_SYSTEM_INSTALL=1` 禁用。初次初始化需要联网；Easy Turn 单个权重约 3.45 GB。建议至少 15 GB 磁盘和 10 GB RAM。
- `test.sh` 离线检查锁对应的环境，不安装包、不下载资源。输出到 `runs/<UTC 时间戳>/`，失败退出非零，跳过不计分。输入 WAV、模型和环境信息可在 `run.json` 核对；重新合成的 WAV 不保证跨 CPU 位级相同。
- 仅跑核心模型：`bash init.sh --lite` 后仍执行 `bash test.sh`。在已初始化的完整环境上，可用 `bash test.sh --lite` 只跑核心，不更改依赖。Mac 等平台的本机 `--lite` 保留为非锁定兼容模式，不算 Linux 基准。

如需固定 **Python 以外**的系统包（包括 FFmpeg），在有 Docker 的机器上使用同样两条入口：

```bash
bash init.sh --container
bash test.sh --container
```

此路径使用固定摘要的 Debian Linux/amd64 基础镜像和签名 apt 快照；本机和容器不共用虚拟环境，模型与报告仍在当前仓库目录。维护方法见 [依赖锁说明](docs/dependency-locks.md)。容器阶段可附加 `--lite` 或 `--only`；arm64 上的模拟运行不应用于延迟对比。镜像不能固定宿主 CPU、内核或调度，跨机器对比延迟时仍需记录硬件。容器运行阶段默认断网；如需访问 RightNow 服务，容器内请用可达地址（Docker 宿主可用 `host.docker.internal`，服务需监听可访问的地址）。

默认不会下载或启动 RightNow 的 GPU 服务；未配置时输出 `SKIPPED`，不计分。若已有本地兼容服务，见 [RightNow 测法](extensions/duplex/README.md)。

已经初始化后，可以按阶段复跑。例如：

```bash
bash test.sh --only speaker --only ke_semanticvad
```

其余阶段名：`silero_smart`、`fsmn`、`smart_public`、`easy_prefix`、`jev_tiny`、`rightnow_duplex`。

RightNow 的 CUDA、权重和服务仍需另行准备。非 Debian/Ubuntu 的本机路径请预装 Python 3.11+（仅用于启动 uv 或兼容模式，需 venv/ensurepip）、FFmpeg、curl、tar、bzip2 和 SHA-256 工具。可用 `AUDIOCMP_PYTHON=python3.12` 指定启动解释器；Linux 基准仍由 uv 使用 3.12.16。

## 怎么读产物

| 路径 | 内容 |
| --- | --- |
| `report.md` | 按模型、干净/噪声、480/800/1200 ms 停顿报告误切、漏判、真句末 P50/P95；另列固定片段对照和误判示例 |
| `results.csv`、`fsmn_results.csv` | 逐条的音频标注、首个判停时点、延迟、误切/漏判；无触发显示为空 |
| `smart_scores.csv` | 每次候选判停的音频时点、概率和本次 CPU 计算开销 |
| `public_scores.csv`、`easy_prefix_results.csv` | 固定片段标签、模型输出、分数或转写，以及有计时的推理耗时 |
| `speaker/`、`ke-semanticvad/`、`rightnow-duplex/` | 各自的子报告、逐样本输出或跳过原因；报告注明样本、标签、运行口径和硬件局限 |
| `jev-tiny/` | Jev-Tiny 固定片段的原始 Noul 概率、逐条标签与计时；CPU 独立环境 |
| `run.json`、`*.log` | 设备、依赖版本、权重和输入清单哈希、阶段成功/失败/跳过、原始执行日志 |
| `manifest.json`、`public_manifest.json` | 可定位每条音频的样本 ID、切点、来源和 SHA-256；上游公开集通过固定修订和种子抽样 |

### 口径

- Silero 32 ms 流送；FSMN 40 ms；Smart Turn v3.2 接 Silero 224 ms 候选门槛，并在持续静音时每隔 128 ms 重判。没有把未来的后半句输入模型。回放只比较首次触发；早于标注句末超过 64 ms 是误切，句末后 2 s 未触发是漏判。
- 合成语音只有一名合成说话者。干净条件与 5 dB 有色加噪成对；代码历史标签 `pink_5dB` 不是准确的 1/f 粉噪。重新生成后以实际 WAV 哈希为准。
- Smart Turn 在 [Easy Turn Testset](https://huggingface.co/datasets/ASLP-lab/Easy-Turn-Testset) 的 96 条真人普通话上做固定片段分类。Easy Turn 与 Smart Turn 在其中 24 条，以及合成音频的统一切点上配对比较。Easy Turn CPU 计时含转写和标签生成。固定片段分类、回放判停延迟、实际开口延迟不可混比。
- 新增 **VoxLock**（目标说话人提取）与 **nomo-pvad**（目标说话人检测）的独立测试。分别看背景泄漏、重叠时保留目标语音，以及目标召回和旁人误触发，不把两类输出混算成判停准确率。
- **KE-SemanticVAD** 输入是文本，不吃音频。单独报告文本完句结果；不含 ASR 误差或时间，不与 Smart Turn、Easy Turn 的音频链路直接排名。
- **Qwen-Audio-3.1-Jev-Tiny** 使用官方 Noul 音频问答头，在固定截断音频上输出说完概率，与 Smart Turn/Easy Turn 比较同输入。只测 Tiny，不把 35B 权重或流式能力视为已测。见 [Jev 测法](extensions/jev/README.md)。
- **RightNow Duplex** 通过其流式 WebSocket 测端点、首段语音和撤销事件；这不等于完整的打断、回声或生产评估。Fish ATD、SoulX-Duplug 和 DualTurn 未接入。

权重来自 [Silero](https://github.com/snakers4/silero-vad)、[FunASR](https://huggingface.co/funasr/fsmn-vad-onnx)、[Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) 和 [Easy Turn](https://github.com/ASLP-lab/Easy-Turn)。Pipecat 特征提取文件保留上游版权。公开真人音频和权重不随 Git 仓库分发；合成语音资源由初始化脚本从上游下载，使用前请查看相应模型及语料许可。

实测见 [音频判停参考](docs/reference-run.md)、[目标说话人等模型报告](docs/extended-reference.md)与 [Jev-Tiny 逐条对照](docs/jev-reference.md)。
