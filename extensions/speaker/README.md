# 指定说话人流式评测：VoxLock 与 nomo-pvad

主流程通过 `bash init.sh` 准备这两项资源，`bash test.sh` 运行；`--lite` 跳过此轨。从已准备的源码目录单跑：

```bash
.venv/bin/python extensions/speaker/eval_speaker.py --root "$PWD" --out runs/speaker-only
```

测试使用 [ERes2NetV2 官方公开示例](https://modelscope.cn/models/iic/speech_eres2netv2_sv_zh-cn_16k-common) 的三段普通话。目标注册与测试是不同句子；两个模型都用相同的前 3 秒干净注册音。目标和干扰分别选能量最大的连续 4 秒并等 RMS 归一化，确定性混合为静音、仅目标、仅干扰、重叠（目标相对干扰 −5/0/+5 dB）六档。每档重置状态。各重叠测试复用一组讲话人，不是独立样本；不存在对人群的泛化评估，也不能用来推断真实设备延迟。数据不会提交到仓库。

| 模型 | 任务 | 日志及指标 |
| --- | --- | --- |
| [VoxLock](https://github.com/arbazsiddiqui/voxlock) | 目标说话人提取（输出声音），显式注册、int8 | 流式输入 20 ms；每种条件保存 16 kHz 单声道 PCM WAV 输入混音与提取输出到 `voxlock_audio/`，逐 160 ms 写入输入、目标、干扰及输出的 RMS。汇总其它人衰减、目标音量变化与形变、重叠 SI-SDR 改善和实际 CPU 计算时间。 |
| [nomo-pvad](https://github.com/tuya/nomo-pvad) | 给 160 ms 音频块打目标说话人存在分数 | 写入模型概率、已知目标/干扰能量代理标签和 CPU 计算时间。阈值 0.5/0.7/0.8 下分别汇总目标召回、误报率及原始计数，不把框内能量阈值当人工标注。 |

两者任务不同，不比较跨指标的“总准确率”；也不把抑制其他人等同于语义判停。日志在运行目录的 speaker 子目录：`report.md`、`summary.json`、`voxlock_frames.csv`、`nomo_pvad_frames.csv`、`voxlock_audio/*_input.wav`、`voxlock_audio/*_output.wav`。输出 WAV 拼接流式 `push` 和末尾 `flush`，按输入时间轴对齐。汇总表中的首次输出时间和缓存滞后按输入/已返回样本数计算；每块 CPU 计算时间不含音频采集、播放或注册。任一模型失败，另一条仍独立执行并留存结果，runner 非零退出。

代码、权重、公开示例版本固定在 `prepare.sh`，所下载的文件有 SHA-256 校验。模型和原始示例留在 `models/speaker/`；测试只读取本地模型。

## VoxLock 同性与异性重叠测试

从仓库根目录运行，指定一个尚不存在的输出目录：

```bash
.venv/bin/python -m extensions.speaker.eval_voxlock_gender --out runs/voxlock-gender
```

从 `resources/men/` 和 `resources/women/` 按固定种子各抽 10 条，每条 WAV 代表不同的人。每位目标各配一名同性和一名异性干扰者，以等 RMS 重叠。每对回放原混音及 `pink_5dB` 混音，共 80 次；后者使用仓库的一阶有色噪声，相对两人混音 5 dB，不是严格粉噪。用 `--seed` 可改变抽样。

注册使用目标 WAV 的前半段，不足 3 秒时尾部补静音。测试使用后半段，不与注册复用样本，但两者来自同一录音。同性和异性条件使用同一目标测试片段。输出包括分组 `report.md`、逐条 `cases.csv`、含样本清单的 `summary.json`，以及 `audio/` 下的注册、参考、输入和输出 WAV。

如果男女目录各有一条 `long.wav`，可用长录音做固定目标：

```bash
.venv/bin/python -m extensions.speaker.eval_voxlock_gender --long-targets --out runs/voxlock-long
```

此模式用两条长录音各自的前 3 秒注册，不补静音。随机抽样排除 `long.wav`，男女各 10 条只作干扰，每条都与两位目标分别混音并复测加噪。目标测试片段取注册之后等长的最大能量窗口；长度以最短干扰录音为上限。结果只覆盖这两位目标，不用于估计人群表现。
