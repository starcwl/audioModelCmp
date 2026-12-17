# audioModelCmp：中文语音判停复测

比较实际执行过的模型，不引用作者成绩冒充本地测试。音频判停、文本完句、目标说话人处理和全双工各自出报告，不做混合排行榜。

## 两条命令

准备 Python 3.12、Bash、curl、tar、FFmpeg 和网络。完整配置在 Linux x86_64 CPU 上验证，Easy Turn 的公开权重约 3.45 GB，还需要下载文本完句、目标说话人和 Jev-Tiny 资源，建议预留至少 15 GB 磁盘和 10 GB RAM。Mac（特别是 Intel）要先确认 PyTorch 和 ONNX Runtime 对应 wheel；没有在本项目中验证。

```bash
bash init.sh
bash test.sh
```

- `init.sh` 创建仓库内的 `.venv`，下载、校验并缓存 CPU 实现的权重与运行资源，生成 102 段中文合成 WAV，下载 96 段带标签的公开普通话样本。首次下载可能需要几分钟。缓存权重校验失败时，删除报错的单个模型文件再运行初始化，不要跳过校验。
- `test.sh` 不下载模型或样本，每次都运行真实推理，将结果写到新的 `runs/<UTC 时间戳>/`。阶段失败写进报告，整体退出非零，不把失败、缺数据或跳过算作模型输出。
- 低资源配置用 `bash init.sh --lite`，仍用 `bash test.sh` 运行；它会明确标记 Easy Turn、VoxLock/nomo-pvad、KE-SemanticVAD、Jev-Tiny、RightNow Duplex 为跳过。已经初始化完整配置但想只跑轻量部分，可以 `bash test.sh --lite`。

默认不会下载或启动 RightNow 的 GPU 服务；未配置时输出 `SKIPPED`，不计分。若已有本地兼容服务，见 [RightNow 测法](extensions/duplex/README.md)。

已经初始化后，可以按阶段复跑。例如：

```bash
bash test.sh --only speaker --only ke_semanticvad
```

其余阶段名：`silero_smart`、`fsmn`、`smart_public`、`easy_prefix`、`jev_tiny`、`rightnow_duplex`。

若要让 Easy Turn 对全部 96 条已缓存的真人普通话音频做固定片段分类，并与 Smart Turn 在同批样本上对照：

```bash
bash test.sh --only smart_public --only easy_public
```

`easy_public` 不属于默认全量运行，结果写入 `easy_public_results.csv`；原有 `easy_prefix` 的 80 条测试保持不变。

要在同一批 96 条真人普通话音频上测试 5 dB 加噪条件：

```bash
bash test.sh --only smart_public_noise --only easy_public_noise
```

先将每条音频转成 16 kHz 单声道，再按样本 ID 的固定种子加入一阶有色噪声，噪声相对原始语音的 RMS 为 5 dB SNR。沿用历史标签 `pink_5dB`，但它不是真正的 1/f 粉噪。结果分别写入 `public_noise_scores.csv` 和 `easy_public_noise_results.csv`，逐条保存加噪输入的 SHA-256；原始 WAV 不修改。两个阶段是可选的，不影响默认测试。

若要在同一批 96 条真人普通话上比较 Smart Turn V2 与 V3.2，见 [V2 对照测试](extensions/smart_v2/README.md)。该独立测试同时运行干净和 5 dB 加噪条件，单独保存 V2 权重，不改变默认测试。

同一 VAD 候选时点的流式误切对照：`.venv/bin/python extensions/smart_v2/stream.py`。它使用已有 102 段合成音频，向两个版本输入相同的因果音频前缀，并单独报告误切、漏判和音频时轴等待。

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
