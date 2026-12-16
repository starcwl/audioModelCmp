# 开源 Audio 模型调研与实测排名（抗干扰 / 轮次判停 / 全双工）

日期：2026-12-16。实测环境：本机 VM，CPU（4 核共享）、内存约 6–8GB、无 GPU。
**实测与纸面严格分开**：标「实测」的数字来自本次在本机实际运行；标「纸面」的来自引用来源，未在本机验证。协议信息以 2026-12-16 查到的公开资料为准，商用前请再核对权重文件自带 LICENSE（很多模型代码与权重协议不同）。

---

## 一、结论先行

1. **判停/轮次**：生产组合 = **Silero VAD（帧级）+ Smart Turn v3.2（语义/韵律判停）**，两者都是宽松协议（MIT / BSD-2）、CPU 可跑。本次实测 Silero 在白噪声 0dB 下静音段误触发率仍为 **0**，是三家实测 VAD 中唯一抗噪不误报的；TEN VAD 边界更灵敏但噪声下误触发明显且协议带竞业限制；WebRTC VAD 加噪即全段误报，只能做干净环境兜底。
2. **抗干扰 ASR**：实测 faster-whisper **base** 抗噪明显强于 tiny 与 SenseVoice-Small（英文样本）：白噪声 5dB 时 base WER 0、tiny 0.182、SenseVoice 0.182；0dB 时 base 0.091 最好。**先增强再识别在本测试中是负收益**：RNNoise 把波形 SNR 提升约 6dB，但 WER 反而变差（伪影伤 ASR）。中文场景纸面首选 Paraformer / FireRedASR + FSMN/FireRed VAD 切分，SenseVoice 胜在多语种+情感/事件标签而非中文精度。
3. **全双工**：真全双工 + 中文 + 可商用，纸面首选 **MiniCPM-o 4.5**（Apache-2.0，9B）；英文极致低延迟选 **Moshi**（CC-BY-4.0 权重，~200ms，但仅英文、需约 24GB 显存）；Qwen3-Omni / Step-Audio 2 / Kimi-Audio 是强语音对话模型但本质轮次式（可打断≠全双工）。本机无 GPU，**全双工模型均未实测**，只给纸面参数。
4. **目标说话人/背景人声**：VAD 本身解决不了——实测背景人声（-6dB）时三家 VAD 静音段误触发率 0.64–0.69。**增补实测（§4.5）**：Silero + CAM++ 说话人 embedding 余弦门控（Apache-2.0、28.3MB、注册音 3s）在异说话人背景音下把静音段误触发率从 0.40–0.50 降到 **0–0.046**，目标段召回保留约 89%（0.61→0.54），总 RTF 约 0.13；但重叠说话时本样本全灭、且原构造的干扰音与目标同为 JFK 本人时任何身份门控都无效。落地组合：**Silero 触发 + embedding 门控（防背景人误触发/误打断）+ Smart Turn 判停**；真重叠分离仍需 TSE（ClearerVoice/WeSep，纸面）。

---

## 二、模型清单

### 2.1 抗干扰：噪声鲁棒 ASR / 语音增强 / 目标说话人提取

| 模型 | 能力 | 协议（代码/权重） | 权重可得 | 中文 | 体积/规模 | 实测 |
|---|---|---|---|---|---|---|
| Whisper / faster-whisper (tiny/base/small…) | 多语种 ASR，噪声鲁棒性随规模上升 | MIT / MIT | 是（HF） | 是（99 语种） | tiny 39M / base 74M（int8 文件 73MB/139MB，实测下载） | ✅ tiny、base |
| SenseVoice-Small | ASR+情感+音频事件标签 | MIT（FunASR） | 是 | 是（中英日韩粤） | 234M，int8 ONNX 227MB（实测） | ✅ |
| Paraformer-large / SeACo-Paraformer | 中文 ASR，非自回归、快、字级时间戳、热词 | MIT 工具包 / Apache-2.0 权重（据二手资料） | 是 | **中文专长** | 220M | ❌ 纸面 |
| FireRedASR2-AED / LLM | 中文 ASR（方言口音、歌唱） | Apache-2.0 | 是 | **中文专长** | 1B+ / 8B+ | ❌ 纸面 |
| Qwen3-ASR | LLM-ASR 多语种 | Apache-2.0（据二手资料） | 是 | 是 | 1.7B 级 | ❌ 纸面 |
| DeepFilterNet3 | 48kHz 实时语音增强 | MIT 或 Apache-2.0 双授权 | 是 | 语言无关 | 2.13M，ONNX 约 8MB | ❌ 未实测（需 torch/多文件 ONNX，本次未跑） |
| RNNoise | 实时降噪（GRU） | BSD-3-Clause | 是 | 语言无关 | 约 87.5K–2.88M（版本差异），模型文件 291KB（实测） | ✅（ffmpeg arnndn） |
| ClearerVoice-Studio：MossFormer2_SE_48K / FRCRN_SE_16K | 语音增强 | Apache-2.0 / Apache-2.0 | 是 | 语言无关（阿里出品） | SE_48K 权重约 211–222MB | ❌ 纸面 |
| MossFormer2_SS_16K | 双说话人分离 | Apache-2.0 | 是 | 语言无关 | checkpoint 约 670MB | ❌ 纸面 |
| ClearerVoice TSE / WeSep 类 | 目标说话人提取（参考音/唇动等条件） | Apache-2.0（ClearerVoice）；WeSep 需逐项核对 | 是 | 语言无关 | — | ❌ 纸面 |
| Resemble Enhance | 降噪+去混响+带宽扩展 | Apache-2.0 | 是 | 语言无关 | CPU 约 0.2–0.5×RT（纸面） | ❌ 纸面 |
| GTCRN | 端侧流式增强 | MIT | 是 | 语言无关 | 48.2K 参数（纸面） | ❌ 纸面 |

注：回声消除（AEC）开源成熟方案主要是 WebRTC AEC3（BSD 风格、随 WebRTC 发布）与 speexdsp AEC；神经 AEC 开源权重少且多为研究协议，本次未实测，选型时优先 WebRTC AEC3 + 降噪串联。

### 2.2 轮次检测 / 判停 / VAD

| 模型 | 能力 | 协议 | 权重 | 中文 | 体积 | 实测 |
|---|---|---|---|---|---|---|
| Silero VAD | 帧级 VAD，8/16kHz，32ms chunk | MIT | 是 | 语言无关（6000+ 语种训练） | ONNX 2.2MB（实测） | ✅ |
| TEN VAD | 帧级 VAD，16kHz，10/16ms hop | Apache-2.0 **+ Agora 附加条件（禁竞业）** | 是 | 语言无关 | ONNX 325KB（实测） | ✅ |
| WebRTC VAD (py-webrtcvad) | 经典 GMM VAD | MIT 封装 / BSD 风格 | 内置 | 语言无关 | 极小 | ✅ |
| FireRedVAD | 流式/离线/多标签 VAD（DFSMN） | Apache-2.0 | 是 | 是（100+ 语种） | 约 0.6M 参数，ONNX 2.4MB（纸面） | ❌ 纸面 |
| FSMN-VAD (FunASR) | 中文管线 VAD | Apache-2.0 | 是 | **中文专长** | 0.4M | ❌ 纸面 |
| Smart Turn v3.2 (Pipecat) | 音频韵律判停（Whisper-Tiny 骨干+线性头） | BSD-2-Clause | 是 | 23 语种（含中文，纸面） | 8M 参数，int8 约 8MB | ❌ 纸面 |
| LiveKit Turn Detector | 文本+声学语义判停 | LiveKit Model License（非标准开源） | 随 SDK | 14 语种（纸面） | v1-mini 本地 CPU | ❌ 纸面 |
| TEN Turn Detection | 文本判停（Qwen2.5-7B 级） | Apache-2.0+附加限制 | 是 | 中英 | 7.6B（纸面） | ❌ 纸面 |
| FireRedChat turn detector / personalized VAD | 判停 + 个性化（目标说话人）VAD | Apache-2.0 | 是 | 中英 | — | ❌ 纸面 |
| pyannote segmentation-3.0 | 说话人分割/VAD（离线 10s chunk） | MIT（HF gated 下载） | 是（需接受条款） | 语言无关 | 约 1.47M | ❌ 纸面 |
| NVIDIA MarbleNet v2 | 帧级 VAD | NVIDIA Open Model License | 是 | 含中文等 6 语种 | 91.5K | ❌ 纸面 |
| Qwen-Audio-Jev / Jev-Tiny（阿里 Token Foundry） | 音频决策：Choice/Noul/Score 一次前向出概率，含轮次结束、语音活动、重叠语音、说话人验证、音质评分等 31 个任务模板；Tiny 支持流式（160ms） | 代码 MIT / **权重 CC BY-NC-SA-4.0（非商业）** | 是（HF FunAudioLLM，2026-11-29/30 公开） | 是（中英等） | 大版 636M 编码器+Qwen3.5-35B-A3B MoE，BF16 约 64.9GiB；Tiny 160M+0.8B，约 1.73GiB，CPU 可跑 | ✅ Tiny（见 §4.4） |

纸面基准（FireRedTeam 自测 FLEURS-VAD-102，帧级 F1）：FireRedVAD 97.57、Silero 95.95、TEN 95.19、FunASR FSMN 90.91、WebRTC 52.30。来源见文末[5][6]，为厂商自测、非独立复核。

### 2.3 全双工 / 轮次感知语音对话（均未实测：本机无 GPU）

| 模型 | 全双工? | 协议（权重） | 中文 | 规模/硬件（纸面） |
|---|---|---|---|---|
| Moshi (Kyutai) | ✅ 原生双流 | CC-BY-4.0（模型卡另有 research only 表述，商用需核对） | ❌ 仅英文 | 7B，PyTorch 约 24GB 显存，延迟约 200ms |
| MiniCPM-o 4.5 (OpenBMB) | ✅ | Apache-2.0 | ✅ 中英 | 9B，GPU 12GB 级（llama.cpp-omni）/ PyTorch demo 28GB |
| Freeze-Omni (腾讯等) | ✅（VAD+状态分类） | 学术/研究用途（+腾讯 AUP 条款） | ✅ 中英 | 7B，首音频平均 745ms（自报） |
| Qwen3-Omni | ❌ 轮次式（可打断、流式） | Apache-2.0 | ✅ 语音输出 10 语种 | 30B-A3B MoE，BF16 显存需求高（78GB 级示例） |
| Qwen2.5-Omni-7B | ❌ 轮次式 | Apache-2.0（3B 为研究协议） | ✅ 中英输出 | 7B |
| Step-Audio 2 mini | ❌ 轮次式（流式） | Apache-2.0 | ✅ 中英（+粤语等识别） | 约 8.3B，权重约 17GB |
| Kimi-Audio-7B | ❌ 轮次式（流式） | MIT（底座 Qwen2.5 Apache-2.0；tokenizer 权重另有 GLM 协议） | ✅ 中英 | 7B |
| GLM-4-Voice-9B | ❌ 轮次式 | GLM-4 自定义协议（商用需向智谱注册） | ✅ 中英 | 9B |
| LLaMA-Omni / Omni 2 | ❌ 轮次式 | 权重仅学术研究 | Omni2 双语版中英 | 8B / 0.5–32B |
| Mini-Omni / Mini-Omni2 | 声称全双工，交付存疑（纸面） | MIT | ❌ 仅英文 | 学术规模 |
| RightNow Duplex v0（RightNow AI） | ✅ 系统级全双工层（非新基座模型）：在 StepFun Step-Audio R1.1（约 33B，原样使用、不含在本仓库）外加轮次/打断/lead-in 控制 + 38.7M 流式编码器与 89.0M turn controller 两个小权重 | Apache-2.0（代码+小权重；底座 Step-Audio 权重协议需另行核对） | 是（HF RightNowAI/duplex-v0，2026-11-30 预览） | ❌ 仅英文（自报，合成 caller 测试） | 仓库约 0.5GB；底座权重约 62.4GiB，需 GPU + StepFun vLLM 镜像；首音频中位 1.0s、完整回答中位 9.2s（自报 Big Bench Audio 100 题，文本 96/100、语音转写后 86/100、误启动 2/100） | ❌ 纸面（无 GPU 跑不动） |

---

## 三、实测方法

- **语音样本**：英文 JFK 演讲片段（openai/whisper 仓库 tests/jfk.flac，11s，参考文本已知）；中文 SenseVoice 测试集 zh.wav（5.6s，「开饭时间早上九点至下午五点」——以 SenseVoice 10dB 输出与听感一致推定，干净版它漏了首字「开」，见下）。
- **VAD 测试音频**（自构造，16kHz）：1.0s 静音 + 语音[0–4s] + 1.5s 静音 + 语音[4–8s] + 1.0s 静音。条件：干净 / 白噪声 10dB / 白噪声 0dB / 粉红噪声 0dB / 背景人声（另一段语音只出现在静音段，-6dB）。指标：帧级 F1（真值=语音段区间，含段内自然停顿，故召回天然 <1，F1 只作相对比较）、**静音段误触发率**（判停最关键）、起始/结束边界误差、RTF（处理时间/音频时长）。
  - Silero：ONNX，512 样本/帧，阈值 0.5；TEN：sherpa-onnx 运行时 + ten-vad.onnx，256 样本/帧，阈值 0.5（注：sherpa 的 is_speech_detected 带状态平滑）；WebRTC：30ms 帧 mode2/3；能量基线：RMS>0.02。
- **ASR 测试**：同一 JFK 样本加白噪声 SNR ∞/10/5/0/-5dB、粉红噪声 0dB；faster-whisper tiny/base（int8，CPU，beam=1）、SenseVoice-Small int8（sherpa-onnx，4 线程）。指标 WER + RTF。增强对比：0dB/-5dB 音频经 RNNoise（ffmpeg arnndn，sh.rnnn 模型）与 afftdn 处理后再识别，并测对齐+最优增益后的波形 SNR。
- 脚本与原始结果：`work/test_vad.py`、`work/test_asr.py`、`work/test_sense.py`、`work/vad_results.json`、`work/asr_results.json`、`work/sense_results.json`。

## 四、实测原始数据

### 4.1 VAD / 判停（帧级；误触发率=静音段被判语音的帧比例）

| 条件 | 模型 | F1 | 精确率 | 召回 | 静音误触发率 | 起始误差(s) | 结束误差(s) | RTF |
|---|---|---|---|---|---|---|---|---|
| 干净 | Silero | 0.756 | 1.000 | 0.608 | **0.000** | +0.31 | -0.42 | 0.011–0.021 |
| 干净 | TEN | 0.822 | 1.000 | 0.698 | **0.000** | +0.06 | -0.36 | 0.012 |
| 干净 | WebRTC m2/m3 | 0.925 | 0.975 | 0.880 | 0.052 | +0.05 | +0.09 | 0.0002 |
| 白噪10dB | Silero | 0.756 | 1.000 | 0.608 | **0.000** | +0.34 | -0.42 | 0.011 |
| 白噪10dB | TEN | 0.875 | 0.824 | 0.934 | 0.459 | +0.34 | +0.38 | 0.009 |
| 白噪10dB | WebRTC | 0.822 | 0.697 | 1.000 | **1.000** | -0.49 | +0.99 | 0.0002 |
| 白噪0dB | Silero | 0.695 | 1.000 | 0.532 | **0.000** | +0.47 | -0.42 | 0.007 |
| 白噪0dB | TEN | 0.757 | 0.721 | 0.796 | 0.706 | +0.36 | +0.99 | 0.009 |
| 白噪0dB | WebRTC | 0.822 | 0.697 | 1.000 | **1.000** | -0.49 | +0.99 | 0.0002 |
| 粉噪0dB | Silero | 0.731 | 1.000 | 0.576 | **0.000** | +0.38 | -0.39 | 0.006 |
| 粉噪0dB | TEN | 0.835 | 0.870 | 0.802 | 0.275 | -0.49 | -0.18 | 0.009 |
| 粉噪0dB | WebRTC | 0.822 | 0.697 | 1.000 | **1.000** | -0.49 | +0.99 | 0.0002 |
| 背景人声-6dB | Silero | 0.650 | 0.688 | 0.616 | 0.642 | -0.49 | -0.42 | 0.012 |
| 背景人声-6dB | TEN | 0.674 | 0.691 | 0.658 | 0.674 | -0.49 | -0.36 | 0.007 |
| 背景人声-6dB | WebRTC | 0.724 | 0.711 | 0.738 | 0.690 | -0.49 | -0.36 | 0.0002 |

解读：
- **Silero 抗噪不误报**：白/粉噪声 0dB 静音误触发仍为 0，代价是召回偏低、起始判定迟约 0.3–0.5s（阈值 0.5 + 段内停顿影响；实际判停通常配 min_silence/阈值调参）。对「判停别乱触发」这是最想要的特性。
- **TEN 边界灵敏、召回高**，干净时起始误差仅 +0.06s；但噪声下误触发 0.28–0.71，需要更高阈值或后处理；且协议带竞业限制。
- **WebRTC 干净时最好、加噪即崩**（10dB 白噪声就全段误报），F1 虚高来自全判语音。只适合干净近讲或作兜底。
- **背景人声三家全灭**（误触发 0.64–0.69）：VAD 分不清「谁在说」，必须上目标说话人提取/个性化 VAD，这不是调阈值能解决的。
- 速度三家都远超实时（RTF ≤0.021），CPU 成本可忽略；WebRTC 最快但无抗噪。

### 4.2 抗干扰 ASR（JFK 英文，WER，越低越好）

| 条件 | faster-whisper tiny | faster-whisper base | SenseVoice-Small int8 |
|---|---|---|---|
| 干净 | 0.000 | 0.000 | 0.000 |
| 白噪 10dB | 0.000 | 0.000 | 0.136 |
| 白噪 5dB | 0.182 | **0.000** | 0.182 |
| 白噪 0dB | 0.182 | **0.091** | 0.273 |
| 白噪 -5dB | 0.636 | 0.591 | **0.409** |
| 粉噪 0dB | 0.227 | **0.091** | 0.136 |
| RTF（约） | 0.07–0.09 | 0.11–0.13 | 0.07–0.11 |

中文样本（SenseVoice，单句）：干净「放时间早上九点至下午五点」（漏首字）、10dB「开饭时间早上九点至下午五点」（全对）、0dB「开饭时间早上九点至下午十点」（五→十）。单样本仅作定性参考。

### 4.3 增强前置是否帮 ASR（实测：不帮）

| 音频 | 波形 SNR（对齐后，dB） | tiny WER | base WER | SenseVoice WER |
|---|---|---|---|---|
| 白噪 0dB 原始 | 2.98 | 0.182 | 0.091 | 0.273 |
| + RNNoise | **9.00** | 0.636 | 0.227 | 0.318 |
| + afftdn | 3.61 | 0.182 | 0.136 | 0.273 |
| 白噪 -5dB 原始 | 1.14 | 0.636 | 0.591 | 0.409 |
| + RNNoise | **4.84** | 0.909 | 0.773 | 未测 |

RNNoise 确实把波形 SNR 抬高约 4–6dB（听感更干净），但三家 ASR 的 WER 全部变差——增强伪影（音乐噪声、语音失真）比原始白噪声更伤识别器。结论：**给人听的链路用增强，给 ASR 的链路喂原始音频**（或只做很轻的增强并实测验证）；DeepFilterNet/MossFormer 这类更强的增强是否也伤 ASR，本次未实测，不能外推。

### 4.4 补充评估（2026-12-16 追加）：Qwen-Audio-Jev 与 RightNow Duplex

**Qwen-Audio-Jev——真实存在，官方开源，但权重非商业。** 阿里 Token Foundry 团队的音频决策模型家族，技术报告 arXiv:2610.21614（2026-10-15 提交，v4 2026-12-08），仓库 github.com/QwenAudio/Qwen-Audio-Jev 与权重（HF FunAudioLLM/Qwen-Audio-3.1-Jev、-Jev-Tiny）于 2026-11-29/30 公开。名字里的 Jev 确实借自 TypeSafe AI 的 typed-decision 原语：给音频+自然语言问题+明确答案空间，一次前向直接出 Choice（2–64 候选概率）/ Noul（二元命题概率）/ Score（有序等级评分），不生成文本。任务模板含轮次结束、语音活动、重叠语音、说话人验证、音质/SNR 评分等，正对本报告的判停与抗干扰判断需求。**协议是硬伤：代码 MIT，权重 CC BY-NC-SA-4.0，商用出局**（与 Freeze-Omni 同级限制）。

纸面成绩（仓库 docs/benchmarks.md 自报）：Smart Turn v3.2 轮次完成准确率大版 96.39% / Tiny 95.49%（ROC AUC 99.20/99.00）；AMI 段级语音活动 93.70/91.30；Tiny 流式 AISHELL-4 VAD F1 95.67%、召回 97.35%（但 EER 18.35%）；VoxCeleb1-O 说话人验证 94.20/93.23。

**实测（Tiny，CPU，同口径样本）**：下载 1.85GB 权重实际运行。官方乐器选择示例答对（bass，0.9983，与 README 自报一致）。用 §三的同一批加噪 JFK 样本问「音频里有人声吗」（Noul）：干净 0.9975、白噪 10dB 0.9976、白噪 0dB 0.9934、白噪 -5dB 0.9921、粉噪 0dB 0.9963；纯白噪声 0.00068、纯静音 0.0228。即**片段级语音存在判断抗噪极强、噪声不误报**，与 Silero 的帧级结论同方向。但代价是延迟：本机每次调用约 26–31s（含 worker 加载；常驻服务会低一些，但 0.8B+160M 编码器在 CPU 上注定不是帧级实时），比 Silero（RTF 0.011）慢三个数量级。中文样本一次调用后端报错未计入。原始数据 `work/jev_results.json`，脚本 `work/test_jev.py`；权重测后已删。

定位：它不是 VAD 的替代品，而是**判停/质检的语义裁判层**——Silero 做帧级触发，Jev 在片段级回答「说完了吗/有人声吗/音质几分/是不是本人」。非商业协议决定它只能进研究/内部评估榜，进不了商用生产榜。

**RightNow Duplex——真实存在，官方开源预览，是系统层不是新模型。** RightNow AI（自称 YC 背景 GPU 研究实验室）2026-11-30 发布的 Duplex v0，HF RightNowAI/duplex-v0，Apache-2.0。它把阶跃星辰 Step-Audio R1.1（约 33B，权重约 62.4GiB，原样使用、不含在仓库内）从「答一整段录音」改造成全双工 WebSocket 端点：静音 240ms 后让语音模型自己用一个 yes/no token 判轮次结束；回复先静默生成、用户继续说就撤回；先想后说，约 1s 先出 lead-in 短句、完整回答中位 9.2s；用户说话 240ms 即可打断。自带两个小权重：38.7M 流式编码器 + 89.0M turn controller。自报 Big Bench Audio 100 题（合成 caller、4 并发/卡）：文本答案 96/100、语音转写后 86/100、首音频中位 1.0s、误启动 2/100。限制自陈：仅英文、合成语音测试、lead-in 的 1.2s 静音门限按自家测试调的、预览版 API 不保证稳定。

**未实测**：需 GPU + 62.4GiB 底座权重 + StepFun vLLM 镜像，本机跑不动，如实标纸面。它的参考意义大于排名意义：证明「强轮次式语音推理模型 + 外置全双工控制层」是可开源复现的路线，且判停可以不训新模型、直接问基座模型一个 token——这与本报告级联方案的思路一致，只是把 ASR+LLM 换成了端到端语音推理模型。代价是 9 秒级完整回答延迟和英文-only，离中文客服可用还远。

### 4.5 增补实测（2026-12-16 追加）：背景人声抗干扰——Silero + 说话人 embedding 门控

**先纠正原构造的一个关键事实**：§三/§4.1 的「背景人声 -6dB」干扰音取自 JFK 演讲的 8–10.5s，与目标段（0–8s）是**同一位说话人**。所以 0.64–0.69 的误触发里混了两种情形：(a) 背景是另一个人（真实场景，身份门控可解）；(b) 背景就是本人（电视里放自己的录音之类，任何身份方法原理上都分不开）。增补测试复用同一时间轴/电平/指标口径，把两种情形分开测。脚本 `work/test_pvad.py`，原始数据 `work/pvad_results.json`。

**方案选型**：3D-Speaker **CAM++**（中英 advanced 版，sherpa-onnx ONNX 导出，28,281,165 字节，192 维 embedding，Apache-2.0，商用可用；论文 VoxCeleb1-O EER 0.65–0.73% 为纸面值）。注册：目标说话人 3s 参考音（JFK 8–11s，与目标段不重叠）提 embedding；推理：因果滑动窗（窗长 0.75–2.0s、步进 0.25s）提 embedding 与注册向量算余弦，帧保留 iff Silero 概率 ≥0.5 且余弦 ≥ 阈值。健全性检查：同人段余弦 0.726/0.824，异人段（中文/英文样本）0.070/0.013，分离度足够。

**结果（静音/背景段误触发率 / 目标段召回 / F1；召回含段内停顿，与 §4.1 同口径）**

| 条件 | Silero 单独 | +门控 窗1.5s 阈值0.3 | +门控 窗1.5s 阈值0.4 | +门控 窗1.0s 阈值0.3 |
|---|---|---|---|---|
| A 原构造：干扰=本人 -6dB | 0.642 / 0.616 / 0.650 | 0.624 / 0.616 / 0.653 | 0.624 / 0.616 / 0.653 | 0.624 / 0.572 / 0.620 |
| B 异说话人（中文样本）-6dB | 0.495 / 0.612 / 0.670 | **0.000 / 0.544 / 0.705** | 0.000 / 0.512 / 0.677 | 0.000 / 0.500 / 0.667 |
| C 异说话人（英文样本）-6dB | 0.404 / 0.608 / 0.682 | 0.046 / 0.544 / 0.696 | **0.000 / 0.544 / 0.705** | 0.046 / 0.500 / 0.658 |
| D 异说话人（中文）0dB（更响） | 0.495 / 0.612 / 0.670 | **0.000 / 0.544 / 0.705** | 0.000 / 0.480 / 0.649 | 0.000 / 0.500 / 0.667 |
| E 重叠：异说话人全程叠在目标上 -6dB | 0.174 / 0.944 / 0.935 | 0.000 / **0.000** / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |

解读：
- **非重叠背景人声：门控有效且便宜**。B/C/D 三个异说话人条件下误触发率 0.40–0.50 → 0–0.046，代价是召回 0.61→0.54（保留约 89%，损失主要在段首窗内混入背景音/停顿的过渡帧）；F1 反而升到 0.70。阈值 0.3–0.4、窗 1.5s 是本样本甜点；阈值 0.5+ 召回掉到 0.32–0.42（窗内含停顿拉低余弦），不可取。注册时长 1s/2s/3s 结果接近（B 条件阈值 0.3 召回 0.50/0.48/0.50、误触发均为 0），1–3s 参考音够用。
- **A 原构造如预期无效**（0.642→0.624）：干扰与目标同声，门控只能靠窗长/停顿差异误打误撞。原报告「三家全灭」的结论对 VAD 本身成立，但不能外推为「身份门控也无解」——真实背景人是异说话人时上表 B–D 才是对应情形。
- **E 重叠说话：本样本全灭，必须如实标**。干扰音 -6dB 甚至 -12dB 全程叠加时，混合音 embedding 被现代录音的干扰人完全主导（与目标余弦约 0.07–0.12、与干扰人约 0.85–0.89），门控把目标段整段关掉。反向测试（现代录音作目标、JFK 作干扰）则正常，说明这至少部分是 JFK 1961 年窄带录音与现代样本的信道/音质不对称，不能断言所有重叠场景都如此；但结论方向明确：**embedding 门控只解决「谁在触发」，不解决「两人同时说时听清目标」**，后者需要 TSE 分离（见下表）或接受 ASR 硬扛。
- **延迟/成本**：每窗 embedding 计算约 20–34ms（窗 0.75–2.0s，2 线程），含 Silero 总 RTF 约 0.10–0.15（窗 1.5s 约 0.13），CPU 实时绰绰有余；算法延迟 = 窗长量级（首判需积累约 1–1.5s 音频），适合防误触发/误打断与轮次归属判定，不适合要求 <300ms 的抢话检测——那种场景先用 Silero 暂定触发、门控结果出来再撤销/确认。段级门控（Silero 段合并后整段判）在本样本更差（合并跨越目标/背景边界，B 条件误触发 0.064、召回 0.508），不如滑动窗。
- 样本局限：目标 1 人、干扰 2 人、单句量级，数字只作相对比较；同性别/同口音/远场混响/电视音量更大等情形未测，阈值须在真实数据上重标。

**纸面备选对比（未实测；许可证/体积/参考要求）**

| 方案 | 做什么 | 协议 | 体积 | 参考/注册要求 | 备注 |
|---|---|---|---|---|---|
| 本次实测 CAM++ 门控 | 身份门控（不分离） | Apache-2.0（3D-Speaker + sherpa-onnx 导出） | ONNX 28.3MB（实测） | 1–3s 目标语音（实测） | 中英训练；CPU RTF 约 0.13（实测） |
| FireRedChat pVAD | 个性化 VAD（embedding 条件注入 VAD，10ms 帧） | Apache-2.0（代码+权重；ECAPA 亦 Apache-2.0） | pvad.onnx 3.94MB + ECAPA 约 89MB（仓库共 93.1MB，纸面） | 约 5s（插件实现取 80,000 采样） | 帧级个性化、理论延迟低于滑动窗门控；完整功能需 LiveKit fork/改版，值得在 LiveKit 栈里实测替换 Silero+门控 |
| ClearerVoice TSE（AV_MossFormer2_TSE_16K / SpEx+） | 目标说话人提取（真分离，可处理重叠） | Apache-2.0（工具包与主要权重） | AV 版 checkpoint 约 735MB（纸面）；音频版 SpEx+ 为 8kHz 参考音条件 | AV 版需同步人脸/唇动视频；SpEx+ 需参考语音 | 非因果、体积大，偏离线/服务端；纯音频场景优先看 SpEx+ 类或 WeSep |
| WeSep | TSE 研究工具包（说话人/空间/视觉/文本线索） | Apache-2.0（第三方组件另列） | 依 recipe（TF-GridNet/pBSRNN 等），无统一小权重 | 参考语音（说话人线索） | v0.1 自述研究预览、生产部署未支持；适合自训/微调路线，不是开箱模型 |

**对排名的影响**：三榜顺序不变。判停榜第 1 名组合在「有注册音、怕背景人误触发」的场景升级为 **Silero（触发）+ CAM++ 门控（身份）+ Smart Turn（判停）**；无注册音时维持原组合。抗干扰榜补一句：重叠人声是当前级联方案的真空区，TSE（ClearerVoice/WeSep）是唯一对症的开源路线，但体积/因果性/部署成熟度都还没到端侧可用，本次未实测。

### 4.6 补充评估（2026-12-16 追加）：Easy-Turn / Smart Turn / VoxLock / nomo-pvad / KE-SemanticVAD / RightNow 小权重

逐个核实身份后，只有 Smart Turn 能在本机 CPU 轻量实测并已接入 `bench.py turn`（init 自动下载权重）；其余五项如实标纸面/未实测及原因，不硬塞数字。

**Smart Turn v3.2（Pipecat/Daily）——已实测。** 仓库 github.com/pipecat-ai/smart-turn，权重 HF pipecat-ai/smart-turn-v3，代码与权重均 BSD-2-Clause。Whisper-Tiny encoder + 线性头约 8M 参数，23 语种含中文；CPU int8 ONNX 8,679,182 字节，输入 16kHz、最多 8s（超长取最后 8s、不足开头补零），输出 P(turn complete)，阈值 0.5。官方测试集准确率 CPU 版 92.63% / fp32 版 93.71%（纸面）。本机实测（同口径样本，原始数据 `results/turn_results.json`）：英文完整句（最后 8s）0.864、截断前 4s 0.183、截断前 8s 0.069；加噪完整句白噪 10dB 0.972、白噪 0dB 0.982、粉噪 0dB 0.972——**判停判断对噪声不敏感**；中文完整句 0.971，但中文截断前 2s 为 0.607 误判 complete（官方警告勿喂极短片段，2s 正属此列）。纯静音 0.988、纯噪声 0.938——**它不是 VAD**，必须在 Silero 检出语音轮次后的静音点调用。单次推理本机约 210–310ms（含 mel 前端、机器负载高时；探针单线程中位约 60ms）。结论：判停榜第 1 名组合的 Smart Turn 一环由纸面变实测，组合成立。

**Easy-Turn（西北工业大学 ASLP + 华为）——纸面，未实测。** 仓库 github.com/ASLP-lab/Easy-Turn，权重 HF ASLP-lab/Easy-Turn，代码与权重 Apache-2.0，论文 arXiv:2509.23938。Whisper-Medium 编码器 + adaptor + Qwen2.5-0.5B 生成式四状态判停（complete/incomplete/backchannel/wait）并同时输出 ASR 转写；中文主力（1,145 小时训练），英文未经官方实证。权重 checkpoint.pt 3.45GB pickle、无 ONNX，官方推理为 WeNet 批处理 + 单卡 GPU（RTX 4090 延迟 263ms、显存 2559MB、自建集四状态准确率 91–98%，均为自报）。本机无 GPU/内存约 6GB 不适合，未下载未实测。定位：GPU 服务器上的中文语义判停（尤其 backchannel/wait 区分是 Smart Turn 没有的），不是 CPU 实时组件；判停榜列为 GPU 场景候选，不动 CPU 榜序。

**VoxLock——原纸面（安全拦截待批准），后经用户批准已实测，见 §4.7。** 仓库 github.com/arbazsiddiqui/voxlock，权重 HF arbazsiddiqui/voxlock，代码与权重 Apache-2.0，论文 arXiv:2610.40727。27M 因果 BSRNN 目标说话人提取，输出隔离后音频波形；免预注册（自动取通话前 15s 声纹，也可传 ≥3s sample），算法延迟 24ms；ONNX int8 两文件合计约 74MiB，pip 依赖仅 numpy/onnxruntime 等、无需 torch，官方单线程 RTF 0.77。自报 Krisp 基准 WER 4.95%、背景词泄漏 0.11/min（未独立验证）；训练为英文（LibriSpeech+AMI），中文无官方数据。本次探针在下载 wheel 核查时被执行安全检查拦截、未获批准运行，故未实测、未接入 bench。定位：与 §4.5 CAM++ 门控互补——门控解决「谁触发」，VoxLock 解决「把目标人声分离出来送 ASR」，且免注册；中文效果与重叠场景表现待批准后实测，暂列抗干扰榜纸面候选（TSE 路线里体积/因果性/部署形态目前最接近可用）。

**nomo-pvad（涂鸦智能 Tuya Nomo）——纸面，未实测。** 官方只发 HF TuyaNomo/nomo-pvad（未找到官方 GitHub），代码与权重 Apache-2.0。18.16M 参数单网络融合 VAD + 目标说话人判别，中英支持；必须注册音（建议 ≥10s），16kHz 按 160ms chunk 输出 P(target)，默认阈值 0.7。权重 nomo_pvad.pt 约 35MB，但推理依赖 torch+torchaudio+librosa+modelscope 全套且首次运行另下 ERes2NetV2 注册模型，本机依赖重、未实测；sherpa-onnx 有第三方 ONNX 集成 PR（非官方，保真度未核实）。定位：与 CAM++ 门控同类但帧级融合、理论延迟更低，中文对口；值得在装 torch 或 ONNX 路线核实后与 §4.5 门控同口径对比，暂列判停榜纸面候选。

**KE-SemanticVAD（KE-Team）——纸面，未实测，且不是音频模型。** HF KE-Team/KE-SemanticVAD，Qwen2.5-0.5B-Instruct 微调的纯文本分类：输入 ASR 转写文本，输出 `<打断>/<附和>` 或 `<完成>/<未完>`，中文主打。权重 988MB，模型卡标 Apache-2.0 但仓库无 LICENSE 文件（商用瑕疵）；官方自测准确率 92.7–99.9%，外部 CoDeTT 基准中/英约 65，泛化差距大。依赖 transformers+torch，本机未实测。定位：级联方案里 ASR 之后的文本语义裁判，与 Smart Turn（音频韵律）互补而非替代；要用须自备流式 ASR 并接受 0.5B 文本模型延迟，判停榜列文本裁判候选。

**RightNow Duplex 小权重单独可跑性——代码核实，未实测。** encoder（155MB）+ controller（356MB）可逐个下载、成对脱离 Step-Audio 底座在 CPU 路径运行（依赖 torch+numpy+safetensors），输入 caller/agent 双路 16kHz 80ms 帧，输出 WAIT/START/STOP/BACKCHANNEL 四类概率；controller 单独不能吃原始音频。官方自陈它判不好 START（precision 0.566），正式系统只用它分 STOP vs BACKCHANNEL，轮次结束靠底座 yes/no judge；英文合成数据训练、中文未验证；CPU 实时性（80ms/步预算）未实测存疑。本机无 torch 未实测。完整系统仍需 33B 底座+GPU，全双工榜第 6 不变；小权重价值在「打断/附和声学裁判」可独立复用，英文场景可考虑，中文不可假设。

**对排名的影响**：三榜榜首不变。判停榜第 1 名组合 Smart Turn 由纸面转实测（加噪不敏感、中文完整句高分，短片段与非 VAD caveat 明确）；新增纸面候选 Easy-Turn（GPU 中文四状态）、nomo-pvad（帧级个性化 VAD）、KE-SemanticVAD（文本裁判）。抗干扰榜新增 VoxLock 为 TSE 候选（后已实测中文/重叠，见 §4.7，列第 3）。全双工榜不变，RightNow 小权重可独立跑的事实补入 §4.4 定位。

### 4.7 VoxLock 实测增补（2026-12-16，用户批准后）

跑法：未安装/运行其 pip wheel（触发执行安全检查），改用已装 sherpa-onnx 2.0.4 内置 VoxLock denoiser
跑官方 release 的 enroll.onnx（12,476,014 B）+ chunk_int8.onnx（66,608,910 B），Apache-2.0，
init 自动下载（幂等）。注册音：JFK[8:11] 3s / 中文句[0:4] 4s / en2[0:4] 4s（中文注册音取自目标同一录音，偏乐观）。
原始数据 `results/voxlock_results.json`，逐样本转写在报告与 `results/logs/VoxLock.log`。

- **重叠提取（核心卖点，成立）**：英文 JFK 目标 + 中文干扰全重叠 −6dB/0dB，faster-whisper base
  WER 提取前 0.23–0.96（两次运行 Whisper 本身有波动）→ 提取后 0.091/0.091；+ 英文干扰 −6dB/0dB
  WER 0.864/1.0 → 0.0/0.0。中文目标 + JFK 干扰 −6dB/0dB，SenseVoice CER（参考「开放时间早上九点至下午五点」，
  假设值）0.154 → 0.077；+ 英文干扰 −6dB CER 0.154 → 0.154（1 字之差，小样本）。英文训练、中文无官方数据，
  但中文目标提取可用。
- **干净直通无失真**：英文干净 WER 0→0，中文干净 CER 0.077→0.077（与未处理相同）。
- **纯背景抑制不可靠（与官方泄漏指标有出入，配对依赖）**：无目标时英文背景（JFK 注册）RMS 0.173→0.009、
  中文背景（en2 注册）0.133→0.010，压掉约 95%，但残余仍能被 Whisper 转出整句；中文背景 + JFK 注册音时
  完全不压（RMS 0.133→0.143，转写完整泄漏）。时间轴背景人声 −6dB（间隙非重叠）VoxLock→Silero
  静音误触发率 0.495，与 Silero 单独相同，CAM++ 门控同条件为 0.0。**结论：VoxLock 管重叠分离、不管触发，
  不能替代 CAM++ 门控，两者互补。**官方 Krisp 泄漏 0.11 词/min 在本小样本的这一配对上未复现。
- **速度**：单线程 RTF 约 0.48–0.50（官方称单线程可实时，量级一致）；4 线程 RTF 0.68 反而更慢
  （int8 线程竞争），部署用 1 线程。加载约 2.4s。

**对排名的影响**：抗干扰榜 VoxLock 由纸面候选升为第 3（重叠人声专科，实测），Paraformer/FireRedASR、
DeepFilterNet3/MossFormer2、RNNoise、tiny 顺延；判停组合不变（触发仍靠 Silero+CAM++ 门控）。

---

## 五、综合排名

### 抗干扰榜（ASR 鲁棒性 + 增强，实测为主）
1. **faster-whisper base**（实测 0–10dB 全程最佳；再往上 small/medium 纸面更强）— 通用抗噪 ASR 首选，MIT。
2. **SenseVoice-Small**（实测 -5dB 反超、中文可用、带情感/事件标签；中高 SNR 英文不如 base）— 中文+多语种+标签场景。
3. **VoxLock**（实测重叠提取：英文目标 0dB 全重叠 WER→0–0.091，中文目标 CER 0.154→0.077，干净直通无失真，RTF 约 0.49；Apache-2.0）— 背景人声/重叠说话专科，提取后送 ASR；纯背景抑制配对依赖、不能替代 CAM++ 门控管触发，见 §4.7。
4. **Paraformer / FireRedASR2**（纸面中文精度更高，CER 约 3–4.6% 级）— 纯中文转写精度优先时选，未实测。
5. **DeepFilterNet3 / MossFormer2_SE**（纸面增强质量第一梯队，协议宽松）— 给人听/录音清理，未实测；喂 ASR 前必须自测。
6. **RNNoise**（实测：听感 SNR +6dB 但伤 ASR）— 只用于人耳链路/通话降噪，极轻量。
7. faster-whisper tiny（实测抗噪明显弱于 base）— 只在算力极紧时用。

### 判停/轮次榜（实测 VAD + 纸面判停模型）
1. **Silero VAD + Smart Turn v3.2 组合**（Silero 实测抗噪零误触发；Smart Turn 已实测：完整句 0.86–0.98、截断句 0.07–0.18、加噪不敏感，见 §4.6）— 生产默认。纸面候选：Easy-Turn（GPU 中文四状态）、nomo-pvad（帧级个性化 VAD，torch 重依赖）、KE-SemanticVAD（ASR 后文本裁判）。
2. **FireRedVAD**（纸面 F1 97.57 居首、Apache-2.0、流式+离线+多标签）— 值得实测替换 Silero 的候选，本次未实测。
3. **TEN VAD**（实测灵敏快，但噪声误触发高 + 竞业协议限制）— 协议能接受且环境较干净时可用。
4. **FSMN-VAD**（纸面中文管线成熟）— 已在用 FunASR/Paraformer 时顺带用。
5. **LiveKit Turn Detector**（纸面语义判停强）— 已在 LiveKit 生态且接受其模型协议时。
6. **WebRTC VAD**（实测加噪即崩）— 仅干净近讲兜底。
- **榜外特别项 Qwen-Audio-Jev-Tiny**（实测片段级语音判断抗噪极强，纸面 Smart Turn 95.49%；但权重 CC BY-NC-SA 非商业 + CPU 单次约 30s 级延迟）— 非商用/研究场景的语义裁判层首选，商用生产不入榜；若其协议放宽，可与 Smart Turn 竞争第 1 名组合中的判停位。

### 全双工榜（全部纸面，未实测）
1. **MiniCPM-o 4.5** — 真全双工+中英+Apache-2.0+端侧可部署，综合首选。
2. **Moshi** — 原生双流、约 200ms 延迟标杆，但仅英文、显存约 24GB、权重协议需核对。
3. **Freeze-Omni** — 中英全双工参考实现，但权重仅学术用途，商用出局。
4. **Qwen3-Omni / Step-Audio 2 mini / Kimi-Audio** — 强轮次式语音对话（可打断），协议宽松；要「真全双工」需外加 VAD/判停/打断逻辑，即回到级联方案。
5. GLM-4-Voice / LLaMA-Omni / Mini-Omni — 协议限制（注册/学术/仅英文）使其排名靠后。
6. **RightNow Duplex v0**（纸面，未实测）— Apache-2.0 全双工控制层 + Step-Audio R1.1 底座，路线可复现且判停设计巧妙；但仅英文、完整回答约 9s、需 62.4GiB 底座权重与 GPU、预览版，排在能直接用的模型之后；价值在架构参考，不在开箱可用。

### 总推荐（按场景）
- **中文语音助手/客服（级联）**：Silero VAD（或实测后换 FireRedVAD）+ Smart Turn 判停 + Paraformer/FireRedASR（中文）或 faster-whisper base/small（多语种抗噪）+ LLM + TTS；增强只进人耳链路，不进 ASR 链路。
- **嘈杂环境**：Silero 阈值调高 + min_silence 拉长防误触发；背景人声场景加 CAM++ embedding 门控（实测误触发 0.40–0.50→0–0.046，见 §4.5）或 FireRedChat pVAD；重叠说话上 VoxLock 提取送 ASR（实测，§4.7），触发仍靠 CAM++ 门控。
- **全双工探索**：有 GPU 先试 MiniCPM-o 4.5（中文）/ Moshi（英文低延迟）；无 GPU 或要商用可控，级联方案仍是正解。
- **端侧/嵌入式**：TEN VAD（注意协议）或 Silero ONNX + RNNoise/GTCRN 降噪（人耳链路）。

## 六、局限与未实测清单
- 实测样本小（英文 1 句 11s、中文 1 句），WER/F1 只作相对比较，不能当基准分数引用；VAD 真值含段内停顿，召回被低估。
- 未实测：Easy-Turn（3.45GB/GPU 路径）、nomo-pvad（torch 重依赖）、KE-SemanticVAD（纯文本/988MB）、RightNow 小权重（无 torch）、DeepFilterNet、MossFormer/ClearerVoice、Paraformer、FireRedASR/VAD、FSMN-VAD、LiveKit/TEN 判停（Smart Turn 已于 §4.6 实测）、pyannote、全部全双工模型、AEC、ClearerVoice/WeSep 等 TSE（VoxLock 已实测 §4.7）；embedding 门控已增补实测（§4.5，目标 1 人/干扰 2 人小样本）。原因：无 GPU / 需 torch 大依赖 / 模型体积与内存限制；已如实标注纸面。
- TEN VAD 官方 Python 包在本机缺 libc++ 无法加载，改用 sherpa-onnx 运行时跑同一 ONNX 权重，状态平滑逻辑与官方包可能有差异。
- 协议信息来自二手汇总与模型卡摘录，商用前逐个核对权重 LICENSE。

## 七、来源（纸面部分）
1. 开源语音智能体全栈与协议核对（2026-11-24 核对）：https://www.aivoicebase.com/blog/open-source-models-for-voice-agents
2. VAD 对比（协议/体积/采样率）：https://www.dograh.com/hub/blogs/open-source-vad-models
3. Smart Turn / LiveKit / Silero 对比：https://menuagentic.com/blogs/silero-vs-smart-turn-v3-vs-livekit-turn-detector-vs-hosted-vad
4. 语音转语音模型版图（全双工/协议）：https://www.fullduplex.ai/blog/sts-model-landscape
5. FireRedVAD 基准与参数：https://arxiv.org/html/2603.10420
6. VAD 工程指南（FLEURS-VAD-102 表）：https://sistc.com/voice-activity-detection-vad-engineering-guide/
7. DeepFilterNet/RNNoise 协议与参数：https://audio.js.org/package/neural-denoise/
8. ClearerVoice/MossFormer 协议：https://localhosted.com/clearervoice-studio
9. FunASR/SenseVoice/Paraformer：https://github.com/modelscope/FunASR
10. 中文 ASR 选型基线（CER 对比）：https://dosmoon.com/aistack/research/chinese-asr-engine-survey/
11. 全双工模型硬件/协议细节：https://duowave.live/open-source-voice-ai
12. Qwen-Audio-Jev：https://arxiv.org/abs/2610.21614 ；https://github.com/QwenAudio/Qwen-Audio-Jev ；权重 FunAudioLLM/Qwen-Audio-3.1-Jev / -Jev-Tiny（HF，license:cc-by-nc-sa-4.0，2026-12-16 核对）
13. RightNow Duplex v0：https://www.rightnowai.co/blog/rightnow-duplex ；HF RightNowAI/duplex-v0（Apache-2.0，2026-12-16 核对）
14. 3D-Speaker CAM++（Apache-2.0，EER/参数）：https://arxiv.org/html/2303.00332v3 ；ONNX 导出 https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models （本次下载文件 SHA-256 53cab20b…a4574b，28,281,165 字节）
15. FireRedChat pVAD 权重与体积：https://huggingface.co/FireRedTeam/FireRedChat-pvad/tree/main ；插件实现细节（5s 注册窗、10ms 帧）：https://deepwiki.com/fireredchat-submodules/livekit-plugins-fireredchat-pvad/7-advanced-topics
16. ClearerVoice AV_MossFormer2_TSE_16K 体积：https://huggingface.co/alibabasglab/AV_MossFormer2_TSE_16K/tree/main ；任务与条件模态：https://arxiv.org/html/2506.19398v1
17. WeSep（Apache-2.0、研究预览定位）：https://raw.githubusercontent.com/wenet-e2e/wesep/master/README.md
18. Smart Turn v3.2：https://github.com/pipecat-ai/smart-turn ；权重 https://huggingface.co/pipecat-ai/smart-turn-v3 （BSD-2-Clause，本次下载 smart-turn-v3.2-cpu.onnx 8,679,182 字节，revision f766f81d）
19. Easy-Turn：https://github.com/ASLP-lab/Easy-Turn ；权重 https://huggingface.co/ASLP-lab/Easy-Turn ；论文 https://arxiv.org/abs/2509.23938 （Apache-2.0）
20. VoxLock：https://github.com/arbazsiddiqui/voxlock ；权重 https://huggingface.co/arbazsiddiqui/voxlock ；论文 https://arxiv.org/abs/2610.40727 （Apache-2.0）
21. nomo-pvad：https://huggingface.co/TuyaNomo/nomo-pvad （Apache-2.0，官方未发 GitHub）
22. KE-SemanticVAD：https://huggingface.co/KE-Team/KE-SemanticVAD （模型卡标 Apache-2.0，仓库无 LICENSE 文件）
