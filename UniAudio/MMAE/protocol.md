# UniAudio ep3 的 MMAE 环境声 Smoke

本轮只验证冻结权重的编辑和评分链路。MMAE 固定为 `65c06372aa3f4bfd5a6131be0078de10377200a0`，数据固定为 `9c5de09799dcabe124f62bc8dd4e5f936709608f`。Challenge 参考基线固定为 `dd8ab692edf5725fee4de5758d00a57c7d4b26ef`。

## 数据和对照

官方 metadata 有 2,000 条。Challenge Single Model 按 `complexity=single` 取 1,003 条，其中 `modality=sound` 274 条。该标签涵盖变更、删除、添加、提取、替换、背景变更、前景变更七类，声轨仍可能含有讲话等内容。单模型 AuK 关闭 Prompt Enhancer，并使输出窗跟随输入时长。官方报告 42.12% IFR、75.78% CR、7.58% EMR，覆盖全部 1,003 条。

Smoke 固定选取 20 条单轮、一个音源、`modality=sound` 的样本。按操作类别轮转，每类按 ID 的 seed 哈希排序。音源上限 20 秒，以限制单样本 AR 开销。选择只看任务标签、消息结构和源音频时长。报告记录筛选边界，20 条分数用于链路验证和配对诊断。

生成清单只含 ID、用户原始编辑指令、源路径、源时长及 SHA256。Rubrics 保留在独立的评分 metadata。编辑组输入文本和两路源 token，指令组输入相同文本，省略两段源 token，复制组按原字节使用源音频。生成两组共享 seed、FP16、top-k、温度和解码步数。保留原始解码 WAV，派生与源时长一致的评分副本，并记录裁剪与末尾补静音量。

## 序列与评分

UniAudio 官方任务字典注册 `speech_edit`，输入为 `text_seq, reason_seq_1, semantic_seq_1`，监督 `reason_seq_2, semantic_seq_2`。原生 `evaluation/speech_edit_ss.py` 负责 8 个音频 codebook 与 1 个文本流的 Mask、Reason/Recon BOS/EOS、Recon 词表偏移以及源前缀后的目标 AR。公开主 CLI 缺少开放域环境声编辑入口，公开文件也未说明环境声编辑监督及发布 ep3 的对应关系。Smoke 使用原生 packer 和生成循环的序列顺序，给环境声编辑任务使用固定任务提示 `Edit the source audio according to the instruction.`。按目标时间窗限制 12.5 Hz Reconstruction 帧数，并在原生 EOS 提前出现时保留实际终止。该路径属于零样本实验性适配。移除源条件同时改变了前缀格式和模型可用信息，所得差异涵盖两种影响。

评分复用 MMAE 的引用音源选择、选项洗牌、解析、3 次有效响应、聚合和 taxonomy。固定版本代码传入 Rubric 引用的整段音频，将时间窗留在问题文本中。官方脚本以两组 TP=4、BF16 vLLM 启动 Judge。V100 方案使用同一 Qwen3-Omni Instruct 发布权重、Transformers 的 FP16 多卡设备映射与 math SDPA，仅输出文本，并让官方 HTTP client 访问回环接口。记录两种运行时的差异。三个对照都使用同一套官方 Rubrics。

验证数据与三组输入隔离、原生 packer 与编解码、Qwen 多卡实际加载及带音频问答、完整 20 条的官方格式评分。单独保留原始模型输出、逐项原始回复、长度调整量和无效判答、完整样本与分母。

## 运行和检查

1. `prepare_smoke.py` 生成两个彼此独立的 manifest 及选择报告。评分 metadata 原封保留官方 Rubrics。
2. `run_smoke_editor.sh` 调用现有 Codec 和 `run_editor.py`，生成两组 token、原始 WAV 和打分 WAV。`inspect_codec_tokens.py` 可在 CPU 上找到超出冻结重建 Codec `[0, 8192)` 边界的 token。遇到 CUDA assert 后可用 `recover_editor_decode.sh` 复用已有 token；保留原分片解码失败日志。
3. `run_judge.py --interface-only` 验证首条复制样本的音频传输与有效判答。`run_smoke_judge.sh` 复用该验证，排队评分三组 20 条。官方 scorer 为缺失输出计零；比较时同时给出产出覆盖率、Rubric 有效票数和独立样本分母。
4. `summarize_smoke.py` 在三个 arm 的官方产物齐备后验证 ID、源条件路由、复制 SHA、生成时长和失败状态，再输出逐样本配对差值。Bootstrap 按源 SHA 抽样，仅纳入两组均有音频且所有 Rubric 均有三次有效投票的共同样本。无源组覆盖率很低时，应优先读覆盖率与失败原因。

本轮运行目录为 `reca:/home/linchudeng/Reca-Audio/UniAudio/mmae/sound_single_smoke_v1`。`predictions/` 保存官方格式清单和生成审计字段，`media.tar.gz` 是本轮原始与评分 WAV、token 及 Codec 诊断，`judge_20/` 保存官方逐 Rubric 回答、逐样本指标与 taxonomy，`smoke_results.json` 保存配对汇总。权重和运行期间的副本使用私有 `/dev/shm` 目录。

## UniAudio 生成专家 LoRA 的编辑迁移对照

运行 `reca:/home/linchudeng/Reca-Audio/UniAudio/mmae/lora_transfer_v1`，比较冻结 Base 和三份各训练 2,048 条的 ReCA-only、T2A-only、Mix adapter。新模型使用 `source_instruction`，三份权重按训练组、Base SHA256、训练预算和各自 SHA256 核验后注入。历史 Base 和复制组复用原评分，Base 的对齐音频从归档恢复后逐条核验 SHA256。四组共用原 20 个 source ID、音频、两路离线 Codec token、原始指令、随机种子和评分 Rubrics。每个新组先运行固定前 3 条，随后继续余下 17 条。已成功生成的样本逐条核验前缀哈希和 Reconstruction 帧上限。

新三组使用上次的同一 Qwen3-Omni revision、权重哈希、官方 scorer 源码和三次有效判答协议。没有可评分音频的条目按官方规范记零，另报告覆盖率和失败原因。原始与评分 WAV 落盘后独立归档。完成时由 `edit_results.json` 保存 Base、复制和 LoRA 三组的 IFR、CR、EMR，以及 LoRA 相对 Base、Mix 相对 T2A-only 的配对区间。与历史 Base 的配对使用同一 Rubric 和评分参数，Base 判答来自历史运行，仍受 Judge 采样随机性的影响。

### 已核验的生成覆盖率

| 模型 | 有可评分音频 | AR 空序列错误 | Reasoning token 越界 |
| --- | ---: | ---: | ---: |
| Base | 20/20 | 0 | 0 |
| ReCA-only | 0/20 | 18 | 2 |
| T2A-only | 20/20 | 0 | 0 |
| Mix | 0/20 | 17 | 3 |

ReCA-only 和 Mix 都完整尝试了 20 条，其 162 项 Rubric 按官方缺失预测规则计零，因而没有有效音频配对可供内容保留和编辑质量分析。T2A-only 的 20 条原始波形和 20 条等长评分副本已解码、校验、归档。逐条验证其输入前缀、seed 和重建帧上限与 Base 匹配。 [逐组覆盖率与失败 ID](results/lora_transfer_v1/editor_coverage.json)

### 最终评分与配对结果

四组均以相同 20 条、每组 162 项 Rubric 为官方分母。T2A-only 的 487 次判答中有 1 次 JSON 解析失败，重试后 162 项均收齐三票。Base 判答复用上一轮的七卡结果，本轮用五张 V100，匹配权重、FP16 推理后端、Rubric 与采样参数。 [最终结果和逐样本配对](results/lora_transfer_v1/edit_results.json)

| 模型 | 可评分音频 | IFR ↑ | CR ↑ | EMR ↑ | 有效 Judge 投票 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 20/20 | 43.17% | 47.48% | 5.00% | 486 |
| ReCA-only | 0/20 | 0.00% | 0.00% | 0.00% | 0 |
| T2A-only | 20/20 | 38.58% | 49.11% | 5.00% | 486 |
| Mix | 0/20 | 0.00% | 0.00% | 0.00% | 0 |
| 原音频复制 | 20/20 | 29.67% | 93.61% | 5.00% | 486 |

T2A-only 相对 Base 的配对 IFR 差值为 −4.58 个百分点，95% CI 为 [−15.83, +5.83]，胜/平/负为 3/13/4。CR 差值为 +1.63 个百分点，95% CI 为 [−5.70, +8.76]，胜/平/负为 5/12/3。EMR 逐条相同。对照使用 20 个独立源 SHA 及 5,000 次配对 bootstrap。结果支持 T2A-only 保住了编辑音频的生成覆盖率，指令遵循、一致性与联合成功率的改善仍无明确证据。

### 原生 AR 边界重放

固定的前三条各用四个模型重放。Base 和 T2A-only 均在三条中产生 Reasoning EOS 并成功切换到 Reconstruction。ReCA-only 和 Mix 的三条均未产生 Reasoning EOS。两组在同样两个样本的第 1、第 13 帧提前产生了 Reconstruction EOS，并在另一条上达到 500 帧上限。上游循环会先检查 Reconstruction EOS 并退出，只有检测到 Reasoning EOS 才切换到 Reconstruction。因此这六次重放确认失败发生在阶段切换前。其余 17 条每组仍按原始失败日志分类，未逐条重放边界。 [阶段重放记录](results/lora_transfer_v1/edit_stage_trace.jsonl)

结合 AudioCaps 开发集，ReCA-only 和 Mix 在真实 Reasoning 条件下的 teacher-forced Reconstruction NLL 从 9.3746 降到 6.9282 和 6.9682。两组的自由文本 CLAP 下降，固定 Edit 路径也出现生成失败。对当前 adapter 和固定样本，重建条件下的预测收益与自由生成的阶段稳定性可以分离。现有证据仍无法区分序列格式、训练监督、任务曝光和共享生成专家的各自作用。 [UniAudio LoRA 开发集结果](../posttrain/protocol.md)
