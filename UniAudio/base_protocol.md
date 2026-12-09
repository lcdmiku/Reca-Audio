# UniAudio 2.0 本地 Base 评测协议

以 [源码和权重审查](README.md) 中固定的官方 revisions 为起点。先冻结数据并完成 smoke，提交实测结果后再启动正式评测。`llm_ep2` 与 `llm_ep3` 的比较和推理设置选择只使用开发集。

| 数据 | 正式规模 | 工程 smoke | 划分规则 |
|---|---:|---:|---|
| AudioCaps official test | 全部可用唯一音频 | 20 | 从官方 CSV 的测试 ID 找本地参考；按 YouTube 片段与文件 SHA 去重；每音频固定一条 caption。原始缺失样本与去重数量入审计。 |
| MusicCaps | 1,000 | 20 | 固定可用音源池，按 seed 哈希排序，去重后抽取。源池已经过可用性过滤，报告实际池大小。 |
| MMAU-test-mini | 1,000 道题 | 20 | 保留官方题号、问题、选项和答案。每题均进入总分，未生成或无效答案单独列明。 |
| Codec reconstruction | VCTK、AudioCaps official validation、MusicCaps 各 200 | 每集 20 | VCTK 固定同一 mic；AudioCaps validation 留出独立 codec 样本；MusicCaps codec 从冻结的正式样本选取，同组文件只存一份。 |
| Development | 200 | — | AudioCaps validation 100、独立 MusicCaps 60、独立 MMSU 音频 QA 40。以实际来源 ID 和音频 SHA 对所有正式集合查交集。未验证来源的留空，禁止从正式集填缺。 |

Smoke 使用固定样本做工程验收，检查路径、解码时长、数值有限性、评分覆盖率与资源。其正式集样本不参与 checkpoint 选择、采样设置选择和模型对比。所有集合保留 seed、样本 ID、caption 或问答、来源标识和参考音频文件 SHA256。审计同时检查可获得的原始录音标识。保留 Base 原训练成员关系未知的限制。

## 指标与 Base 选择

| 任务 | 主口径 | 实施检查 |
|---|---|---|
| T2A | Stable Audio Open 的 OpenL3 FD、PaSST KL、CLAP | 固定 scorer commit、权重 SHA、采样率和波形对齐。可加官方 CNN14 路线作为独立对照。 |
| T2M | MusicGen 口径的 FAD/KL、额外 CLAP | 固定各嵌入和分类模型，名称包含实际后端。 |
| Audio Caption | CIDEr、GPT Relevance/Fluency | 主口径使用选定的一条参考 caption。多参考 CIDEr 若运行则单列。记录 judge 型号、提示、温度和原始响应。 |
| Music Caption | GPT Relevance/Fluency | 与 Audio Caption 统一 judge 配置和提示版本。 |
| Audio QA | MMAU Accuracy | 沿用官方选项匹配口径，另记录原始响应和无效输出。 |
| Codec reconstruction | 论文 Table 1 | 声音/音乐用 ViSQOL 和 AudioBox；VCTK 用 PESQ、STOI、UTMOS、ViSQOL、说话人相似度。记录 24 kHz 重建和指标重采样、参考对齐、codec 版本。 |

开发比较统一用同一 prompt、seed、预处理与时长控制。先固定 scoreboard。以 AudioCaps 与 MusicCaps 的 CLAP 和开发 QA Accuracy 的任务级排序等权汇总，平局以 Audio Caption CIDEr 再以 `ep3` 判定。其余指标报告为分项和质量检查。任何设置变化只在开发集测试。配置和最终权重冻结后，同一正式样本清单可用于后训练对照。

## T2A 和 T2M 时长

- 两项任务固定以 10 秒为生成目标。ReasoningCodec 的 Reconstruction Token 帧率为 12.5 Hz，AR 在保留原有 EOS 的同时，最多返回 125 帧 Reconstruction Tokens。Reasoning 阶段沿用上游生成逻辑。参考音频和时长在推理完成后才进入评分流程。
- 评分以 24 kHz 对齐。先从参考音频开头取最多 10 秒，保留本身较短的片段。生成音频从同一起点裁至同样的样本数。自然 EOS 导致生成不足时，仅在评分副本末尾补静音，并逐样本记录补齐的样本数。原始解码 WAV 与参考文件分别保留。
- 所有生成指标读取同一对等长波形，评分 JSON 记录原始参考与生成长度、评分样本数、采样率和评分副本 SHA256。当前 AudioCaps Test 有 106 条参考短于 10 秒，MusicCaps 有 996 条参考略长于 10 秒。这两类样本均按上述规则处理。

## 执行与验收

1. 两组文本生成的入口只读 `id`、`caption`、seed，目录隔离参考音频。用固定 seed 检查并记录前缀和生成 token 的哈希，独立于参考路径。理解和 codec 任务加载固定 manifest 的音频。
2. 首轮只取 `ep3` 与共享 codec 资产。记录 Python/PyTorch、driver、脚本 SHA、环境、GPU、CPU RSS 与峰值 VRAM。对实际一张 V100 的各阶段吞吐测量后，为可用卡分配离线编码、AR 和波形解码。每批分片建独立清单，合并前检查覆盖和重复。
3. 每任务把预期 ID、输出 ID 与评分 ID 做精确集合比对。生成失败、缺文件、无效答案、缺评分均单独记录。分布指标保留使用样本数；只有对应清单完整才作为正式结果。按原始音频或题目的 ID 连接逐样本分数，保存对 Base 的配对差值和按独立录音分组的 bootstrap 输入。
4. 在服务器用户目录约 400 GiB 的约束内，按阶段装载备选权重；`ep2` 只在开发比较需要时引入。确认其它实验仍依赖的 checkpoint 后再释放空间，所有原有评测记录继续保留。

## 复用入口

- `prepare_base_data.py` 输出带音频哈希的 manifest、严格的 `*_text_only.jsonl` 和采样缺口审计。`prepare_development_audio.py` 从固定的公开数据 revision 和服务器 MMSU 补开发候选。`prepare_vctk_subset.py` 按固定种子从 VCTK 官方 ZIP 只提取指定 mic2 文件，并校验 ZIP 成员 CRC。
- `fetch_smoke_weights.sh` 记录固定权重 revision、大小与实际下载 SHA256。`run_base_stage.py` 使用上游推理函数，分别执行 tokenization、AR 推理和 codec 解码，保留逐条耗时、生成 token 或音频，记录峰值分配与保留显存。V100 上 codec 仅将其四处 BF16 autocast 改为 FP16，支持以 FP32 运行同一路径作为对照。
- `run_base_smoke.sh` 校验六套 20 条清单，按当时的空闲卡分派模型阶段。`summarize_smoke.py` 校验成功状态、样本覆盖及导出 WAV 的 SHA256。
- `score_generation.py` 在配对音频完整时计算本地 CLAP、Stability PaSST KL 及补充的 CNN14 FD、TorchVGGish FAD。`score_caption.py` 保存单参考 CIDEr，`score_codec.py` 保存 VCTK 的起点对齐 STOI。`paired_metrics.py` 校验两组样本与划分完全相同，支持逐样本 CLAP、KL、CIDEr、QA 和 STOI 的按录音组配对 bootstrap。FAD 和 FD 需要从整组嵌入重新计算。

正式 Base 选择时，服务器如无法同时驻留 `ep2` 与 `ep3`，按顺序下载并评测，只择优保留最终 checkpoint。保存双方的来源 revision、SHA256 和完整开发结果，避免为节省空间改变评分设置。
