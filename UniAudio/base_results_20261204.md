# UniAudio 2.0 本地基线结果

正式基线选定 `llm_ep3`。155 个排队任务全部成功。正式生成、Caption、QA 及 Codec 重建均覆盖完整，所有已执行指标按冻结清单计分。生成使用 FP16，目标 10 秒。评分时生成与参考逐对等长。

## 开发集选型

| 指标 | 样本数 | ep2 | ep3 | ep3 − ep2 的配对 95% CI |
|---|---:|---:|---:|---:|
| T2A CLAP | 100 | 0.1103 | 0.1407 | [−0.0056, +0.0663] |
| T2M CLAP | 60 | 0.2605 | 0.2682 | [−0.0266, +0.0413] |
| MMSU QA Accuracy | 40 | 11/40，27.5% | 4/40，10.0% | [−30.0, −7.5] 个百分点 |
| Audio Caption CIDEr | 100 | 0.5814 | 0.5534 | [−0.2003, +0.1390] |

按预先约定的三项排序，ep3 在两个生成指标领先，以两票选定。两个 CLAP 的区间均跨零，因此选型体现了本轮偏重生成的规则，领先幅度还需要更多独立样本才能估计。正式测试集只评测 ep3。完整权重 SHA256 为 `2f71136c7410e3958bc32abe7f82854f36f874a06f3fcd7a4a1eb84aa1801330`。

[选型与逐样本配对统计](base_v1_10s/selection.json)

## 正式结果

表中差值是本地减论文的描述性差值。不同的参考清单、生成协议或评分后端限制了与论文的直接比较。 [UniAudio 论文 Table 1、5、23、24](https://arxiv.org/html/2602.04683v3)

| Benchmark / 任务 | 有效数 | 指标 | 本地 | 论文 | 差值 | 口径说明 |
|---|---:|---|---:|---:|---:|---|
| AudioCaps T2A | 883 | CLAP ↑ | 0.1191 | 0.17 | −0.0509 | LAION 非融合，固定每个唯一音频一条 Caption |
| AudioCaps T2A | 883 | PaSST KL ↓ | 3.4828 | 3.26 | +0.2228 | Stability PaSST，固定本地清单和 10 秒评分 |
| AudioCaps T2A | 883 | CNN14 FD ↓ | 49.6393 | 50.69 | — | 本地 CNN14，论文逐项实现未确认 |
| MusicCaps T2M | 1,000 | CLAP ↑ | 0.2704 | — | — | 固定本地 1,000 条，LAION 非融合 |
| MusicCaps T2M | 1,000 | PaSST KL ↓ | 1.7922 | 1.80 | — | 使用 Stability Audio 实现，论文引用 MusicGen |
| MusicCaps T2M | 1,000 | TorchVGGish FAD ↓ | 1.4552 | 3.44 | — | 原始浮点嵌入，本地采样清单 |
| AudioCaps Caption | 883 | CIDEr ↑ | 0.6347 | 0.69 | −0.0553 | 单参考 COCO CIDEr |
| MMAU-test-mini | 1,000 | 官方选项匹配 Accuracy ↑ | 9.4% | — | — | 全部 1,000 题计入 |
| VCTK Codec | 200 | STOI ↑ | 0.8743 | 0.85 | +0.0243 | 10 kHz 共享前缀，固定 mic2 样本 |
| VCTK Codec | 200 | Wideband PESQ ↑ | 2.2927 | 2.36 | −0.0673 | 本地 16 kHz 共享前缀 |
| VCTK Codec | 200 | Narrowband PESQ ↑ | 2.7241 | 2.93 | −0.2059 | 本地 8 kHz 共享前缀 |

PESQ 复用了原始重建 WAV，使用 `pesq 0.0.4`。两侧先转单声道、重采样，从同一起点截至共同长度。所用波形与源文件均通过 SHA256 检查。 [WB 逐样本结果](base_v1_10s/vctk_pesq_wb.json) · [NB 逐样本结果](base_v1_10s/vctk_pesq_nb.json)

T2A 有 33/883 条 WAV 提前结束，其中 31 条在评分副本末尾补静音。T2M 有 14/1,000 条提前结束并补齐。106 条 T2A 参考和 4 条 T2M 参考短于 10 秒，评分双方按相同长度处理。883 条 Audio Caption、1,000 条 Music Caption 和三套各 200 条 Codec 重建均保存原始输出，无样本失败。

## Sound 和 Music 的重建质量

Meta AudioBox Aesthetics 0.0.4 分别评估两套各 200 对参考和 Codec 重建音频。每对从起点取共同长度。下表依次列出内容愉悦度 CE、内容有用性 CU、制作复杂度 PC、制作质量 PQ。 [Meta AudioBox 评分器](https://github.com/facebookresearch/audiobox-aesthetics) · [使用的权重版本](https://huggingface.co/facebook/audiobox-aesthetics/tree/9b1dd8e5df9af7216e836a98974fe3b82c56ded6)

| 集合 | 波形 | CE | CU | PC | PQ |
|---|---|---:|---:|---:|---:|
| AudioCaps validation | 参考 | 3.750 | 5.317 | 3.356 | 5.993 |
| AudioCaps validation | Codec 重建 | 3.519 | 4.752 | 3.585 | 5.666 |
| MusicCaps | 参考 | 6.033 | 6.591 | 5.235 | 6.821 |
| MusicCaps | Codec 重建 | 5.892 | 6.483 | 5.136 | 6.736 |

重建减参考的 PQ 配对差值为 AudioCaps **−0.327**［−0.392，−0.268］，MusicCaps **−0.085**［−0.154，−0.019］。这些结果描述冻结 Codec 的重建质量。T2A／T2M 的音质继续以正式表中的 FD／FAD 记录。

[AudioCaps 逐样本 AudioBox](base_v1_10s/audiobox_sound.json) · [MusicCaps 逐样本 AudioBox](base_v1_10s/audiobox_music.json)

## MMAU 格式敏感性

官方判分要求输出覆盖正确选项的词，并避开其他选项独有的词。原始 1,000 条结果逐条重算仍为 **94/1,000**，其中 473 条只输出选项字母。仅额外接受无歧义的单个选项字母或唯一选项原文，原输出得到 **362/1,000**。这项诊断保留全部 1,000 题作分母。 [官方评分实现](https://github.com/Sakshi113/MMAU/blob/main/evaluation.py)

原入口只识别已标注的 A–D，25 题的后续选项在 Prompt 中重复标签。修复后使用同一 checkpoint、原离线 Audio Tokens、同一 seed 重跑这 25 题，另存修正版。严格正确数仍为 **94/1,000**，格式宽容诊断为 **361/1,000**。因此标签重复没有改变总体严格分数，答案格式仍是这轮 QA 结果的主要影响因素之一。

| 领域 | 样本数 | 修复后严格正确数 | 修复后格式诊断正确数 |
|---|---:|---:|---:|
| 环境声 | 333 | 22 | 160 |
| 音乐 | 334 | 27 | 105 |
| 语音 | 333 | 45 | 96 |

[原 QA 审计](base_v1_10s/qa_format.json) · [25 题修订后的 QA 审计](base_v1_10s/qa_format_promptfix.json)

## 产物与待补口径

- 冻结基线位于服务器 `/home/linchudeng/Reca-Audio/UniAudio/baselines/base_v1_10s/`，保留生成音频、所有样本结果和运行日志。本地保存 [正式汇总](base_v1_10s/final_report.json)、[协议摘要](base_v1_10s/protocol.json) 和 [任务完成记录](base_v1_10s/completion.json)。
- 补充评分和 QA 修复位于服务器 `/home/linchudeng/Reca-Audio/UniAudio/baselines/base_v1_10s_addendum/`，两个版本各自保留。已释放本轮未选中的 ep2 临时副本，约 27.2 GiB 内存盘空间。
- 正式 Caption 的 GPT Relevance／Fluency 尚缺评分凭据。OpenL3 FD、MusicGen 原版 FAD/KL，以及 Codec ViSQOL、UTMOS、说话人相似度仍未验收。
