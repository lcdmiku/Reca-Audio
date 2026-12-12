# UniAudio 自回归后训练验证顺序

## AR 训练契约

- 以冻结的 `llm_ep3` 为起点。ReCA-only 使用注册的 `reason_to_semantic` 段顺序，输入真实 Reasoning，监督 Reconstruction。T2A-only 复用冻结基线的 TTA 文本前缀，监督 Reasoning 和 Reconstruction。音频两段均保留 BOS/EOS，Reconstruction 使用配置中的词表偏移。公开仓库给出了任务格式，实际预训练 Prompt 与采样权重未知。
- 打包 `[B,T,9]`，8 个音频 codebook 在前，文本流在最后。右侧 padding 的模态 Mask 和监督均关闭。传给官方 `Model_stage3.forward` 的输入是 `t[:-1]`，目标是 `t[1:,:8]`，模态和监督 Mask 保持全长供模型切片。训练使用因果时间注意力和帧内 teacher forcing，关闭推理 KV cache。Caption、文本流、padding 和 ReCA 的 Reasoning 前缀均不计 CE。
- CE 在 FP32 计算，8 个 codebook 等权，分母是实际监督的 codebook token 数。Reasoning 与 Reconstruction 分别记录 NLL 和、正确 token 数和分母。训练 CE 含边界；开发阶段额外拆分内容 token 和 BOS/EOS，以排查提前终止。公开 helper 默认权重长度为 3 且用全部帧作分母，因此这里明确实现 8 流监督。等权是本地实验约定。 [官方 Model_stage3 前向和 CE helper](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_models/model_new.py)

## V100 工程验收

- 第一轮使用合成的 63 帧 Reasoning 和 125 帧 Reconstruction，micro-batch=1，固定 ReCA/T2A/ReCA/T2A 的 4 次曝光。模型其余参数 FP16 冻结，仅 `projection.weight` 使用 FP32 权重并接受 autocast 梯度。AdamW 固定 `2e-5`，显式 GradScaler，先 unscale 再裁剪。冻结 Base、训练配置和参与计算的合成批次哈希绑定到运行。
- 两步后原子保存可训练参数、优化器、GradScaler、CPU/CUDA RNG、累计曝光与有效更新数。连续路径和恢复路径执行同一后两步，比较最终权重和训练轨迹。先检查 8 流监督计数、未来帧改变不影响早期预测、冻结参数无梯度也无原地修改，然后记录每步梯度、AMP scale、跳步及峰值显存。
- 合成 token 仅用于验证代码、数值和显存。改用真实 train 清单后再做短 smoke，核对样本来源、缓存 SHA、长度分布和实际梯度。真实训练清单应事先与开发集、正式集按源片段 ID 与 SHA 查交集。同一音频的不同 Caption 共享同一划分。

2026-12-06 单卡实测通过四步更新。ReCA 每条监督 0 个 Reasoning token 和 1,016 个 Reconstruction token，T2A 分别监督 520 和 1,016 个。改动未来帧后早期 logits 最大差为 0。更新仅涉及 6,291,456 个投影参数。所有梯度有限且发生裁剪，裁剪前范数为 2.21–39.57，AMP scale 保持 128。第 2 步存盘后恢复，同一进程中重放的后两步 Loss、梯度和最终投影权重逐位一致。显存峰值为加载期 allocated 19.29 GiB、训练期 allocated 10.28 GiB、训练期 reserved 19.30 GiB。 [工程实测原始记录](engineering_smoke_v1.json)

已有官方 AudioCaps train 池的 7,070 个音频路径均存在，对冻结开发集和各正式清单的可用 AudioCaps ID、SHA256、YouTube ID 交集均为 0。开发集 200 条中 160 条有 YouTube ID，MMAU-test-mini 的来源比对仅覆盖可得的文件哈希。当前审计比对清单中的摘要，真实选用的音频会在 Codec 编码入口复核文件 SHA256。 [训练池排重记录](train_pool_preflight.json)

## 独立开发集四组

| 组 | 条件和监督 | 对照用途 |
| --- | --- | --- |
| Base | 固定 `llm_ep3` | 直接复用冻结开发集已有结果，核验全部生成协议后再对照 |
| ReCA-only | 真值 Reasoning → Reconstruction CE | 看 Reconstruction 监督是否改变纯文本的两段生成 |
| T2A-only | Caption → Reasoning 与 Reconstruction CE | 衡量同预算的常规文本生成后训练 |
| Mix | 相同数据上的 ReCA 与 T2A，固定 1:1 任务序列 | 测试联合训练能否保留文本条件生成 |

三个训练组共用初始权重、可训练模块、样本顺序、有效批量、优化器、精度和预算。固定相同总音频曝光数和计划更新数，逐组报告实际更新数、两个任务的样本数，以及 Reasoning 和 Reconstruction 的监督 token 总量。Mix 采用每条曝光只走一种任务的 1:1 调度，因此单任务曝光约为相应纯组的一半。

- 首要比较是冻结开发集的 100 条 AudioCaps T2A。沿用已有 prompt、生成 seed、10 秒目标、Codec 和评分器。配对报告 CLAP、长度与失败率，保留音质指标。开发集音乐 60 条及理解 40 条用于检查跨任务变化。
- 每个候选同时跑固定样本的 teacher-forced 两段 NLL/accuracy 和纯文本自由生成。自由生成分别记录 Reasoning 和 Reconstruction 的长度、边界、非法 token 和失败阶段。对固定真值 Reasoning 的 Reconstruction NLL 与实际自由生成质量分别报告，便于区分语义规划漂移和重建退化。
- 开发集确定候选、参数范围和全部生成配置后，才使用冻结正式清单和现有 Base 对照。原正式基线的 10 秒、评分对齐、指标及产物保持冻结。

## 首轮 LoRA 执行配置

`llm_ep3` 的 Generation Expert 两层 `attn.qkv` 和 `attn.proj` 添加 LoRA，rank 8、alpha 16、dropout 0，共 229,376 个可训练参数。AdamW 固定默认 betas 0.9/0.999、weight decay 0。单卡 micro-batch 1，梯度累积 4，FP16 autocast、FP32 adapter 和 CE，梯度范数裁剪 1.0。从 7,070 条去重官方训练池按固定种子和 ID 排序抽取 2,048 条。自然短音频保留原长，长音频取开头 10 秒。冻结 Codec 缓存两路离散 token。

以累计曝光窗口作为统一 schedule 索引。每个训练组 2,048 条不同音频和 512 次计划更新，26 次 warmup 到峰值 `5e-5`，再 cosine 衰减到 `5e-6`。Mix 在每个更新窗口固定两条 ReCA 和两条 T2A。两任务先分别按有效监督 token 对累积梯度归一化，再各加权 0.5。最终 checkpoint、逐样本两阶段的监督计数、每次实际 LR、梯度范数与跳步记录分组保存。正式训练对照使用同一批次序列和相同初始 LoRA。

64 条真数据 Mix 工程验收为 16/16 次有效更新，ReCA/T2A 各 32 条，实现末步 checkpoint 恢复后逐位相同。AMP scale 保持 128，裁剪前梯度范数 0.74–3.98，16 次更新中 15 次触发裁剪。单卡训练期峰值 allocated 10.14 GiB、reserved 19.31 GiB。第 16 次更新实际 LR 为 `3.0769e-5`，仍处于 warmup。同序列前 128 条单独覆盖第 26 次更新峰值及其后 6 次衰减更新。 [64 条真实数据原始结果](results/lora_audio_v1/smoke/result.json)

128 条复验完成 32/32 次更新，第 104 条曝光达到 `5e-5` 峰值，其后 6 次更新均成功。末步 checkpoint 重放逐位一致，AMP scale 保持 128。裁剪前范数 0.74–4.59，31/32 次触发裁剪，单卡训练期峰值 allocated 10.14 GiB。首轮三组保留相同裁剪阈值，开发报告同时记录训练全程的裁剪频率。 [128 条峰值复验结果](results/lora_audio_v1/peak/result.json)

## 三组训练实测

三组使用相同排序和离线 Token 哈希，均完成 2,048 条独立样本和 512 次有效更新。GradScaler 保持 128，三组均无跳步。运行目录为 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/lora_audio_v1`，最终 checkpoint 位于 `{reca,t2a,mix}/after2048.pt`，逐样本监督和更新日志见各组 `windows.jsonl`。

| 训练组 | ReCA / T2A 曝光 | 裁剪更新 | 裁剪前梯度范数中位数 | 峰值训练 allocated |
| --- | ---: | ---: | ---: | ---: |
| ReCA-only | 2,048 / 0 | 512/512 | 3.333 | 10.08 GiB |
| T2A-only | 0 / 2,048 | 0/512 | 0.397 | 10.15 GiB |
| Mix | 1,024 / 1,024 | 511/512 | 2.206 | 10.15 GiB |

同一裁剪阈值下，ReCA 与 Mix 基本每步裁剪。这是实际训练动力学差异，需纳入任务比较解释。训练前 128 次与后 128 次更新使用不同训练样本，带 ReCA 的组中其 Reconstruction 训练 NLL 均下降约 0.94–1.00 nats/token。应以独立开发集判断自由生成效果。

## 100 条开发集双阶段诊断

每组在 AudioCaps 开发集的 100 条文本提示下完成生成。Base 与冻结运行逐样本核对 seed、前缀 SHA、Reasoning 和 Reconstruction token SHA，100/100 一致。教师强制诊断每组使用 41,792 个 T2A Reasoning 目标和 100,912 个 Reconstruction 目标，各组分母相同。

| 模型 | T2A 格式 Reasoning NLL ↓ | T2A 格式 Reconstruction NLL ↓ | 仅真实 Reasoning 条件的 Reconstruction NLL ↓ |
| --- | ---: | ---: | ---: |
| Base | 4.7174 | 5.8956 | 9.3746 |
| ReCA-only | 4.7323 | 5.9080 | 6.9282 |
| T2A-only | 4.6814 | 5.8875 | 9.3705 |
| Mix | 4.7139 | 5.8963 | 6.9682 |

NLL 单位为 nats/token，在完整联合词表上计算。ReCA-only 与 Mix 均在其已见的 ReCA 任务格式上大幅改善。T2A 格式共享 Caption 和真实音频目标历史，以上分数用于定位阶段变化。自由生成从文本开始，自行采样两段 token，因此需要单独比较最终音频。

## 100 条开发集自由生成结果

四组各有 100/100 条成功生成和解码，按同一批样本评分。CLAP 用 LAION 非融合，KL 用 Stability PaSST，FD 用 CNN14。使用冻结的逐条 seed、10 秒目标和参考等长评分。原始波形和两段 token 保留在服务器私有运行目录，开发集逐样本结果另存于 `development/`。

| 模型 | CLAP ↑ | PaSST KL ↓ | CNN14 FD ↓ | 平均 Reasoning 帧 | 平均 Reconstruction 帧 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.1407 | 3.4336 | 72.02 | 118.03 | 124.35 |
| ReCA-only | 0.1011 | 3.6294 | 73.73 | 119.79 | 124.48 |
| T2A-only | 0.1556 | 3.2988 | 72.25 | 54.11 | 124.77 |
| Mix | 0.0952 | 3.6311 | 72.29 | 106.31 | 123.04 |

| 配对 CLAP 对照 | 平均差 | 95% CI | 胜 / 平 / 负 |
| --- | ---: | ---: | ---: |
| ReCA-only − Base | −0.0396 | [−0.0657, −0.0127] | 38 / 0 / 62 |
| T2A-only − Base | +0.0149 | [−0.0154, +0.0442] | 54 / 0 / 46 |
| Mix − Base | −0.0455 | [−0.0729, −0.0188] | 45 / 0 / 55 |
| Mix − T2A-only | −0.0604 | [−0.0918, −0.0290] | 42 / 0 / 58 |

置信区间按 100 个独立源音频进行 5,000 次配对 bootstrap，反映本次固定训练和生成随机种子下的样本变异。四组均有 100 条 Reasoning EOS，生成的两段均无非法 token。自然 Reconstruction EOS 分别为 5、2、6、7 条，其余受 125 帧上限约束。T2A-only 的 Reasoning 平均长度 54.11 帧，接近开发集真实 Reasoning 的 50.24 帧。其 CLAP 上升方向仍有统计不确定性。

当前 ReCA-only 和 Mix 的已确认收益集中在给定真实 Reasoning 的重建预测。两组的自由生成 CLAP 均低于 Base，Mix 也低于等总预算的 T2A-only。Mix 的 T2A 曝光为 T2A-only 的一半，且原生 ReCA 与 T2A 使用不同序列格式和不同来源的 Reasoning 历史。此次结果支持当前配置的任务对照，尚无法定位退化由格式差异、任务剂量或更新方向中的哪一项造成。 [完整开发集评分和配对记录](results/lora_audio_v1/development/development_results.json)

## MMAE 编辑迁移

相同三个 adapter 在固定 20 条 MMAE 上评测。Base 与 T2A-only 均为 20/20 条可评分，ReCA-only 与 Mix 均为 0/20。T2A-only 的 IFR、CR、EMR 为 38.58%、49.11%、5.00%，Base 为 43.17%、47.48%、5.00%。IFR 和 CR 的配对区间均跨零。固定前三条的阶段重放显示，ReCA-only 与 Mix 在进入 Reconstruction 之前即退出或耗尽全局帧预算。已归档原始音频、官方逐项评分与重放结果。 [MMAE 协议和完整四组结果](../MMAE/protocol.md)

## 生成侧全参数 ReCA Smoke

2026-12-07 从原始 `llm_ep3` 启动。使用已审计 AudioCaps 训练顺序的前 16 条和离线 Codec token。八张 V100 各跑 micro-batch 1，每次全局更新 8 条，共两次更新。每条以真实 Reasoning 为条件，只监督 Reconstruction 的 8 个流。AdamW 固定 `2e-5`，以全局有效 token 数归一化，梯度裁剪为 1。FSDP `FULL_SHARD` 分片四个可训练模块的 FP32 主权重、梯度和优化器状态，FP16 前后向并以 FP32 归约。冻结模块 FP16 复制，ReasoningCodec 在本进程未加载。 [PyTorch 2.6 FSDP](https://docs.pytorch.org/docs/2.6/fsdp.html)

`Model_stage3.forward` 将离线 Reasoning 输入冻结 Audio Embedding、Understanding Expert 和共享 Backbone，音频位置的隐状态交给 `audio_generation_expert`。局部解码器输入把该隐状态与冻结 Audio Embedding 提供的帧内 teacher-forcing 历史拼接。监督梯度沿 `Reconstruction CE → audio_head → decoder → projection → audio_generation_expert` 反传。Text Embedding 和文本 head 归入冻结 Backbone 路径，Text CE 关闭。

| 模块 | 参数量 | 第 2 步裁剪后梯度 L2 | 两步累计实际权重差 L2 |
| --- | ---: | ---: | ---: |
| `audio_generation_expert` | 201,341,952 | 0.800808 | 0.426886 |
| `projection` | 6,291,456 | 0.207372 | 0.076706 |
| `decoder` | 243,288,064 | 0.558283 | 0.453193 |
| `audio_head` | 201,785,344 | 0.063439 | 0.294062 |

四组参数全入优化器，共 652,706,816 项。冻结 AR 参数共 4,211,441,664 项，含 Audio Embedding 302,678,016、Understanding Expert 302,011,392、Text Embedding 394,002,432、共享 Backbone 其余 3,212,749,824。优化器持有的对象集合与白名单精确匹配。八个 rank 的冻结参数均无梯度，其设定 FP16 精度后与两步更新后的 SHA256 逐模块一致。

两次更新均成功，GradScaler 保持 128，裁剪前全局梯度范数为 89.78 和 11.71。每卡静态估算 9.06 GiB，含冻结 FP16 参数 7.84 GiB 和四个生成模块的 FP32 参数、梯度、AdamW 双矩分片 1.22 GiB。训练期各卡峰值 allocated 最大 11.02 GiB，reserved 最大 14.07 GiB。加载模型时峰值 allocated 为 19.29 GiB。静态估算省略激活、通信缓冲和 allocator 开销。两步使用不同音频，所以 NLL 只用于验收数值，持续训练与生成效果仍需独立验证。

服务器运行目录 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/full_generation_smoke_v1`，记录两次更新、各 rank 的冻结摘要和显存。 [完整八卡实测记录](results/full_generation_smoke_v1/result.json)

### 64 条稳定性与跨进程恢复

延长到同一训练序列的前 64 条和 8 次更新。第 4 步保存 8 个 FSDP 分片，总量 7.29 GiB。写入逐分片 SHA256 并原子提交清单后，连续进程完成后四步并退出。全新八进程重新加载冻结 Base 和已提交分片，按同一游标重放后 32 条曝光。恢复绑定 Base、Codec、训练清单、实际 Token 文件 SHA、八卡 FSDP 布局及本实验的固定学习率。

恢复后的四步 Loss、裁剪前梯度范数、最终可训练权重、AdamW 状态与 GradScaler 在八个 rank 上逐位一致。两路径冻结参数均无梯度，更新前后 SHA256 一致。8 步均成功，GradScaler 保持 128。裁剪前全局范数在 6.13–89.78，8/8 次触发阈值 1。最高单卡训练 allocated 11.07 GiB、reserved 14.13 GiB，加载 allocated 19.29 GiB。训练检查点保存在服务器私有 `/dev/shm`，逐步记录与分片摘要保存在运行目录。 [恢复结果](results/full_generation_resume_smoke_v1/verification.json) · [连续路径](results/full_generation_resume_smoke_v1/continuous.json) · [恢复路径](results/full_generation_resume_smoke_v1/resumed.json)

### 原生推理导出与固定样本复验

从第 4 步、32 条曝光的已提交分片按 rank 顺序还原四个生成模块。导出文件包含 652,706,816 个 FP32 参数，共 2,610,843,548 字节。载入原始 `Model_stage3` 后仅覆盖这四个模块，再统一转换为 FP16。四组参数与 Base 的相对 L2 差在 0.164%–0.229%，单个参数的最大绝对差约为 `8.03e-5`。Base 与导出 SHA256 分别记录于回执。 [导出回执](results/full_generation_inference_smoke_v1/export_receipt.json) · [数值核对](results/full_generation_inference_smoke_v1/export_weight_diff.json)

T2A 取冻结 AudioCaps 开发清单前 8 条，推理清单只传入 ID 和 Caption。Edit 复用前三条 MMAE 环境声样本、同一缓存源 Token 与指令，并使用原有的 `speech_edit` 实验性适配。两臂沿用各任务的 prompt、逐样本 seed、温度 0.9、top-k 50 和 CFG 1.0，使用同一冻结 ReasoningCodec 解码 25 步。T2A 的 Reconstruction 上限为 125 帧，Edit 延用逐样本原配置时长。单卡 AR 峰值 allocated 19.29 GiB，成功解码臂峰值 9.14 GiB。

| 固定样本 | 模型 | 到达 Reasoning EOS | 到达 Reconstruction BOS | 有效 WAV |
| --- | --- | ---: | ---: | ---: |
| T2A | Base | 8/8 | 8/8 | 8/8 |
| T2A | 全生成侧 ReCA，第 4 步 | 8/8 | 8/8 | 8/8 |
| Edit | Base | 3/3 | 3/3 | 3/3 |
| Edit | 全生成侧 ReCA，第 4 步 | 0/3 | 0/3 | 0/3 |

两臂的 16 条 T2A WAV 都是 10.00 秒。Base 的 8 条 seed、前缀及两段 Token SHA256 与既有冻结运行逐条一致。相同前缀和 seed 下，第 4 步权重在 8 条 T2A 上的两段 Token SHA256 都发生了变化，本轮未计算生成质量分数。

第 4 步权重的 Edit 有两条首帧即输出 Reconstruction EOS，另一条用完 500 帧仍未输出 Reasoning EOS。没有样本产出可解码的 Reconstruction Token，三个失败均发生于 Codec 之前。此现象在固定样本上复现了上一轮 ReCA-only 与 Mix LoRA 的阶段失败。当前 ReCA 训练只监督给定真实 Reasoning 后的 Reconstruction，并更新两阶段共用的生成模块。共享参数引起的阶段边界变化是待验证假设，三个固定样本不足以归因到具体模块或估计正式 Edit 成功率。 [逐样本核验](results/full_generation_inference_smoke_v1/verified.json)

服务器运行目录为 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/full_generation_inference_smoke_v1`，临时权重与音频位置见该目录的 `scratch.path`。本轮只执行导出、推理和核验。

### 多样化的 ReCA 文本提示

新配置为 `随机重建提示 → 真实 Reasoning → 真实 Reconstruction`。通过 `--reca-prompt-bank runs/scripts/const.py` 启用，复用 Audio-Omni 训练入口使用的 357 条原文。每次曝光用训练 seed 和全局样本位置独立抽取一条。文本使用 UniAudio 的任务提示分隔符和文本流，8 个音频流仍承载原有 Reasoning 与 Reconstruction。Loss Mask 由任务类型决定，ReCA 继续只监督 Reconstruction。

生成侧全参数 Smoke 和 LoRA 的 ReCA-only、Mix 入口支持此配置。Mix 只在 ReCA 曝光采样，T2A 曝光继续使用原生任务 Prompt 加对应 Caption。训练记录包含提示索引，checkpoint 协议包含有序提示及分词结果的 SHA256。复用音频 Codec 缓存；新配置需从原始 Base 启动独立实验。省略该参数可复现旧的纯音频 ReCA。

单张 V100 上用原始 ep3 FP16 模型前向核验了两条真实 AudioCaps 样本。两次抽到不同提示，长度分别为 28 和 30 个文本 Token。移除新增文本后，两个批次的音频 Token、路由和监督标签与原纯音频版本逐项一致。每条实际监督 0 个 Reasoning Token、1,024 个 Reconstruction Token，前向 Loss 有限，优化器更新次数为 0。 [服务器实测](results/reca_prompt_smoke_v1/result.json)

### 生成侧全参数正式训练矩阵

Base 复用冻结的原始 ep3。ReCA-only、T2A-only、Mix 各从同一 Base 起跑，使用已审计的同一 2,048 条 AudioCaps、同一顺序和同一 Codec 缓存。四张 V100 每卡 micro-batch 1、累积 2 次。全局每步 8 条，共 256 次更新。训练范围为四个生成模块的全部 652,706,816 个参数。使用 FP16 FSDP、FP32 主权重与梯度归约、AdamW 恒定学习率 `2e-5`、weight decay 0 和全局裁剪 1。

ReCA 曝光从 357 条提示中确定性抽样，只监督 Reconstruction。T2A 曝光走原生任务 Prompt 与 Caption，同时监督 Reasoning 和 Reconstruction。Mix 每步各 4 条，两任务分别按该次更新的全局有效监督 Token 归一化后各权重 0.5。每 64 次更新提交一份含优化器和 RNG 的 FSDP checkpoint，新分片提交后轮换同组旧分片。

服务器运行目录为 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/full_generation_matrix_v1`。三组顺序为 ReCA-only、T2A-only、Mix。每组原始更新日志在 `{reca,t2a,mix}/train.log`，checkpoint 根目录记录在 `scratch.path`。checkpoint 当前保存在服务器临时内存盘，重启前需导出或迁移需要保留的权重。

三臂各完成 256/256 次更新。损失均有限，GradScaler 保持 128，冻结模块的 SHA256 在三臂所有 rank 一致。终点分片逐一核对 SHA256 后导出 652,706,816 个 FP32 生成参数。 [训练核验结果](results/full_generation_development_v1/verified_training.json) · [ReCA 导出](results/full_generation_development_v1/reca_export.json) · [T2A 导出](results/full_generation_development_v1/t2a_export.json) · [Mix 导出](results/full_generation_development_v1/mix_export.json)

| 组 | ReCA / T2A 曝光 | 裁剪次数 | 裁剪前梯度范数中位数 | 单卡训练峰值 allocated |
| --- | ---: | ---: | ---: | ---: |
| ReCA-only | 2,048 / 0 | 256/256 | 4.208 | 12.64 GiB |
| T2A-only | 0 / 2,048 | 256/256 | 3.166 | 12.63 GiB |
| Mix | 1,024 / 1,024 | 256/256 | 3.757 | 12.64 GiB |

开发集使用既有 100 条 AudioCaps 和固定 20 条 MMAE 环境声。T2A 生成输入只有 Caption，使用已冻结 seed、CFG 1、top-k 50、温度 0.9、125 帧及 Codec 25 步。T2A 评分将生成与参考波形对齐到同一参考时长，使用 CLAP、PaSST KL 和 CNN14 FD。Edit 沿用既有源 Token、指令、单样本时长和相同的 MMAE 判分配置。评分 Rubric 在生成后才进入评判模型。服务器评测目录为 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/full_generation_development_v2`，复用 `full_generation_development_v1` 校验后的导出文件。

### 恢复型 Edit 监督消融

两臂沿用同一 Base、2,048 条有序 AudioCaps、有效 batch 8、256 次更新和四个生成侧模块。统一 FP16、AdamW `2e-5`、裁剪 1。资源允许时使用四卡 FSDP、每卡累积两条。只有一张空闲卡时使用单卡、每步累积八条。第一组启动时选定拓扑，第二组复用。两个训练序列完全一致。`restore_reconstruction` 仅监督目标 Reconstruction。`restore_both` 保持 Reconstruction 项权重不变，增加目标 Reasoning 的 CE。两段各以全局有效 Token 数归一化。Reasoning BOS/EOS 属于可监督边界，源段和任务提示均为条件。

原始目标复用已经验证的 Codec 缓存。源音频先对齐 16 kHz，采用 Audio-Omni 的 16→4→16 kHz 重采样，再转回 UniAudio 的 24 kHz。源 Reasoning 和 Reconstruction 都由同一低通源音频经冻结 Codec 编码。八条恢复指令按全局样本位置确定性抽样。训练协议绑定源清单、源 Token、原始目标 Token 和提示词 SHA256。

服务器运行目录为 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/restoration_edit_matrix_v1`。准备和训练日志分别在 `prepare.log`、`encode_*.log` 和两臂的 `train.log`，checkpoint 每 64 步轮换。后续用未见的 Add/Remove 音频和冻结 T2A 开发集检验迁移。

两组正式运行均使用 GPU 7，单卡每步累积 8 条，各完成 256 次更新。两组的冻结模块摘要、提示索引和逐步目标 Reconstruction 监督计数均一致。每组共监督 2,068,944 个 Reconstruction Token，双监督组额外监督 856,472 个 Reasoning Token。两组 GradScaler 均保持 128，单卡训练峰值 allocated 均为 20.75 GiB，全部更新触发阈值为 1 的梯度裁剪。两个终点校验分片 SHA256 后独立导出。 [验收与参数变化](results/restoration_edit_development_v1/verified_training.json) · [仅 Reconstruction 导出](results/restoration_edit_development_v1/restore_reconstruction_export.json) · [双监督导出](results/restoration_edit_development_v1/restore_both_export.json)

开发集评测目录为 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/restoration_edit_development_v1`。复用 100 条纯文本 AudioCaps 和 20 条环境声 MMAE 的既有协议。另取冻结开发清单的前 20 条 AudioCaps 验证低通恢复的两段 teacher-forced NLL，与目标 Reasoning 首帧第一个码本的 BOS–Reconstruction EOS logit 差。

20 条 MMAE 已完成两臂原生 AR 配对生成。仅 Reconstruction 监督组有 1 条产出有效两段 Token，17 条在目标 Reasoning EOS 前输出 Reconstruction EOS。双监督组有 19 条产出有效两段 Token，1 条提前输出 Reconstruction EOS。逐样本对照有 18 条从失败转为有效，两组共同成功和共同失败各 1 条。有效 Token 序列率配对差为 +90 个百分点，逐样本 bootstrap 95% CI 为 [75, 100] 个百分点，10,000 次重采样，seed 为 26061207。该结果衡量原生阶段切换和有效 Codec 索引，音频解码及内容保留、指令遵循指标由后续评分给出。 [逐样本阶段记录](results/restoration_edit_development_v1/early_edit_ar.json)

| 20 条独立低通恢复样本 | Reasoning NLL | Reconstruction NLL | 首帧 BOS–Reconstruction EOS 平均 logit 差 | BOS 高于 EOS |
| --- | ---: | ---: | ---: | ---: |
| Base | 4.891 | 6.285 | +11.26 | 20/20 |
| 仅 Reconstruction | 4.785 | 5.603 | −7.68 | 2/20 |
| Reasoning ＋ Reconstruction | 4.395 | 5.575 | +22.09 | 20/20 |

仅 Reconstruction 组的 Reasoning 段平均 NLL 低于 Base，首帧却明显偏向终止。双监督组既改善了两段 NLL，也恢复了音频条件下开始目标段的能力。首帧 logits 来自低通恢复格式下的 teacher forcing。MMAE 的 20 条结果来自另一批源音频及编辑指令的原生自由生成。 [独立恢复诊断](results/restoration_edit_development_v1/heldout/summary.json)

#### 完整 AudioCaps T2A 结果

三组均成功生成并解码 100/100 条。逐样本核对了文本前缀与生成 seed，以及评分用的原始参考音频、对齐帧数和 CLAP crop seed。临时 FLOAT WAV 的 PEAK 时间戳会改变文件 SHA256，复跑同一输入确认了解码后的参考 PCM 逐样本值一致。

| 模型 | CLAP ↑ | PaSST KL ↓ | CNN14 FD ↓ | 生成 Reasoning 平均帧数 | T2A 格式 Reasoning / Reconstruction NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.1407 | 3.4336 | 72.02 | 118.03 | 4.717 / 5.896 |
| 仅 Reconstruction | 0.0756 | 3.5738 | 80.99 | 92.68 | 4.760 / 6.037 |
| Reasoning ＋ Reconstruction | 0.0765 | 4.0849 | 77.85 | 50.64 | 4.834 / 5.992 |

仅 Reconstruction 和双监督相对 Base 的配对 CLAP 分别下降 0.0651［−0.0985, −0.0327］和 0.0642［−0.1045, −0.0248］。双监督相对仅 Reconstruction 的 CLAP 差为 +0.0009［−0.0327, +0.0339］，PaSST KL 增加 0.5111［+0.1474, +0.8939］。两组 FD 均高于 Base，FD 仅报告点估计。

三组都无需补静音的 86 条样本上，双监督相对 Base 的 CLAP 差仍为 −0.0474［−0.0897, −0.0059］。双监督在低通恢复格式下能更好地预测 Reasoning，在纯文本 T2A 格式下的 Reasoning NLL 反而高于 Base。自由生成的 Reasoning 平均长度从 118.03 帧降至 50.64 帧，接近开发集真实 Reasoning 的 50.24 帧。长度接近与文本对齐下降同时出现。 [T2A 完整结果](results/restoration_edit_development_v1/tta/development_results.json) · [补静音及 PaSST 配对分析](results/restoration_edit_development_v1/paired_audit.json)

#### 完整 MMAE 结果

| 模型 | 可解码输出 | IFR ↑ | CR ↑ | EMR ↑ |
| --- | ---: | ---: | ---: | ---: |
| Base | 20/20 | 43.17% | 47.48% | 5.00% |
| 复制源音频 | 20/20 | 29.67% | 93.61% | 5.00% |
| 仅 Reconstruction | 1/20 | 1.67% | 4.17% | 0.00% |
| Reasoning ＋ Reconstruction | 19/20 | 41.92% | 61.82% | 0.00% |

表中为 MMAE 官方全体 20 样本口径，缺失输出计零。162 条 Rubric 共需 486 份有效票。Base 和复制对照各有 486 份，仅 Reconstruction 和双监督分别有 27 份和 462 份。每条已解码样本的所有 Rubric 均有三份有效票。两训练组共同可评分的样本只有一条，质量对照采用双监督与 Base 共同成功的 19 条。

双监督相对 Base 的 19 条配对结果为 IFR +1.32［−6.67, +9.21］、CR +16.42［+3.06, +31.13］、EMR −5.26［−15.79, 0.00］，单位为百分点。把生成失败按官方规则计零后，20 条的 CR 差仍为 +14.35［+0.95, +29.42］。与直接复制的 19 条配对中，双监督 IFR 差为 +12.89［−2.11, +28.07］，因此当前样本对指令优势仍有较大不确定性。Add 和 Remove 的共同有效样本分别只有 2 条和 3 条，分项分数仅用于查看案例。 [MMAE 官方汇总及逐样本配对](results/restoration_edit_development_v1/edit_results.json) · [覆盖、操作及复制对照分析](results/restoration_edit_development_v1/paired_audit.json)

在同一恢复型 Edit 序列下，目标 Reasoning 监督改善了目标音频段的启动和零样本 Edit 的出音覆盖。双监督组相对 Base 的内容一致性提高，指令遵循和完全匹配的优势未得到支持。两种恢复训练均降低了纯文本 T2A 的 CLAP，当前结果支持将音频条件与文本条件的迁移分别验证。

#### T2A 退化的归因边界

在上一轮完整生成矩阵与本轮共同的 99 条 AudioCaps 上，Base、原生 T2A-only、旧 ReCA/T2A Mix、仅 Reconstruction 恢复、双监督恢复的 CLAP 依次为 0.1405、0.1140、0.1452、0.0745、0.0774。双监督恢复相对 T2A-only 的逐样本差为 −0.0366［−0.0715, −0.0010］。旧 Mix 与 Base 的区间跨零。各组共享原始 ep3、2,048 条训练数据、有效 batch 8、256 次更新、生成侧白名单和恒定学习率。旧矩阵用四卡，新矩阵用单卡，序列格式和监督归一化也不同。此历史对照定位风险，因果判断仍以本轮两臂和后续单变量实验为主。 [旧矩阵逐样本开发结果](results/full_generation_development_v1/development_results.json) · [本轮 T2A 配对结果](results/restoration_edit_development_v1/tta/development_results.json)

- 训练配置。恢复组的 micro-batch 为 1，累积到 8 后更新。GradScaler 始终为 128，256 次更新均成功。两组每步触发阈值为 1 的裁剪，裁剪前范数中位数为 4.30 和 8.02。双监督增加的梯度会与 Reconstruction 梯度一起裁剪，因此两组 Reconstruction 项的归一化系数相同，裁剪后的实际贡献仍可能不同。
- 训练数据。训练清单包含 2,048 个唯一 YouTube ID 和音频 SHA256，1,777 条为 10 秒，平均 9.87 秒。恢复组在相同音频上只见到一种低通扰动，同一段音频的源与目标在事件和时间结构上对齐。八条指令表达相同恢复操作，音频样本的 Caption 未进入恢复条件。低通源的 Reconstruction Token 仍可能提供足够的低频与时间结构来完成任务。现有结果没有把数据规模与数据格式分开干预。
- 参数更新。四个生成侧模块共有 652,706,816 个可训练参数。AdamW 使用恒定 `2e-5`，无 weight decay，编码器和 Backbone 的摘要一致。双监督组 Audio Generation Expert 的逐参数绝对位移 RMS 为 `3.21e-4`，旧 T2A-only、旧 Mix 分别为 `2.63e-4`、`3.04e-4`。双监督组 Audio Head 的对应位移 RMS 为 `5.28e-4`，低于旧 T2A-only 的 `5.42e-4`。位移幅度无法定位哪个模块造成语义退化。Learning rate、AdamW 与更新范围从未在该恢复配置下独立消融。
- 训练目标。恢复配对教模型在音频条件下生成目标段，T2A 要求由 Caption 生成 Reasoning。双监督组在独立低通恢复格式的 Reasoning NLL 为 4.395，优于仅 Reconstruction 的 4.785。换成 T2A Caption 条件后，双监督组 Reasoning NLL 为 4.834，高于 Base 的 4.717。双监督组和仅 Reconstruction 组的 T2A CLAP 差接近零，说明新增 Reasoning 监督的 Edit 收益没有随之出现在这批纯文本 T2A 上。排除生成端补静音后，两种恢复训练相对 Base 的 CLAP 仍下降。逐样本的 teacher-forced Reasoning NLL 变化与 CLAP 变化的 Spearman 相关分别约为 0.00 和 −0.05，阶段归因需要在相同 Caption 下直接交叉使用 Base 和双监督模型自由生成的 Reasoning。

下一项诊断可固定 Caption、目标时长、Codec 和 Reconstruction 随机数，在 Base 与双监督间交叉 Reasoning Token 生成来源和接续 Reconstruction 的模型。若继续训练，以同样的 T2A 样本和更新数，比较原生 T2A-only 与相同 T2A 主损失加恢复辅助损失。额外恢复前向的计算量需单独报告。

### 保留 T2A 曝光的恢复辅助损失对照

A 从原始 ep3 训练原生 T2A。B 对同一个 T2A 批次追加低通恢复分支，使用 `L = L_T2A + 0.1 × (L_restore_reasoning + L_restore_reconstruction)`。A、B 的 T2A 项使用相同的全局有效 Token 归一化。恢复两段各以有效 Token 数归一化，两个分支的梯度累积到同一次 AdamW 更新前统一裁剪。与旧版 1:1 Mix 相比，本方案额外计算恢复分支，原生 T2A 曝光完整保留。

两组从原始 ep3 开始，共用同一批 2,048 条 AudioCaps，每步 8 条、256 步，同一组四张 V100、同一 FP16 FSDP 拓扑、AdamW `2e-5`、裁剪阈值 1 和四个生成侧模块。B 额外处理同一批音频的 2,048 次恢复前向与反向。完整复用冻结的 Codec 目标 Token 和上一轮的低通源 Token。训练前核对两套缓存的 8,192 个文件。B 在第一步前复核 A 留下的逐 rank T2A 序列、路由、监督掩码与样本位置哈希。训练结束自动比对每步 T2A Token 分母和冻结参数摘要。

服务器运行目录为 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/t2a_restoration_aux_v1`。A、B 依次运行，日志为 `t2a/train.log` 和 `t2a_restore_aux/train.log`。分片 checkpoint 每 64 步轮换到 `scratch.path` 记录的临时内存盘。

两组各完成 256 次更新并提交终点。逐 rank T2A 序列哈希、逐步 T2A 监督计数和冻结参数哈希均一致。两个原生 T2A 首步的监督计数分别为 3,376 个 Reasoning 与 8,152 个 Reconstruction Token，NLL 逐项一致。B 的恢复分支监督相同的目标 Token，使用独立归一化和 0.1 权重。两组均有 256 步触发裁剪，裁剪前梯度范数中位数分别为 3.166 与 3.721。 [终点核验](results/t2a_restoration_aux_v1/training_verified.json) · [逐 rank 输入摘要](results/t2a_restoration_aux_v1/tta_batches.json)

开发集评测独立运行于 `reca:/home/linchudeng/Reca-Audio/UniAudio/posttrain/t2a_restoration_aux_development_v1`。模型由核对 SHA256 的终点分片导出。A、B 在各两张 V100 上以相同的逐样本 seed 推理。100 条 AudioCaps 的生成入口只读取 ID 和 Caption，生成上限为 125 帧，评分音频按参考时长对齐（最长 10 秒）。20 条 MMAE 沿用同一编辑清单、源 Token、编辑指令及评分 Rubric，Rubric 仅进入评分器。沿用 CFG 1、top-k 50、温度 0.9、Codec 25 步和历史评分器。评分报告包含 B 相对 A 的配对 CLAP 及 MMAE IFR、CR、EMR，并保留覆盖和失败记录。历史 Base 作为参照。 [A 导出](results/t2a_restoration_aux_v1/t2a_export.json) · [B 导出](results/t2a_restoration_aux_v1/t2a_restore_aux_export.json) · [评测清单哈希](results/t2a_restoration_aux_v1/manifest.sha256)

#### AudioCaps T2A

三组各生成并解码 100/100 条。逐条核验音频 SHA256、参考文件、评分帧数和 CLAP crop seed。Base、A、B 分别有 5、2、1 条生成音频需要补静音。

| 模型 | CLAP ↑ | PaSST KL ↓ | CNN14 FD ↓ | 生成 Reasoning 平均帧数 | T2A 格式 Reasoning / Reconstruction NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.1407 | 3.4336 | 72.02 | 118.03 | 4.717 / 5.896 |
| A，原生 T2A | 0.1235 | 3.5615 | 72.13 | 50.96 | 4.739 / 5.954 |
| B，T2A + 0.1 恢复辅助 | 0.1300 | 3.4057 | 72.75 | 51.84 | 4.747 / 5.950 |

B 相对 A 的配对 CLAP 差为 +0.0064［−0.0242, +0.0371］，KL 差为 −0.1558［−0.5320, +0.1924］。三组均不需补静音的 93 条上，B 相对 A 的 CLAP 差为 +0.0061［−0.0252, +0.0372］。B 相对 Base 的 CLAP 差为 −0.0107［−0.0456, +0.0243］。区间均跨零，当前样本无法确认纯文本生成改善或达到等效。两臂的 Reasoning 长度接近，且均低于 Base。FD 为集合级点估计。 [T2A 报告](results/t2a_restoration_aux_v1/tta/development_results.json) · [逐样本配对与补静音检查](results/t2a_restoration_aux_v1/paired_audit.json)

#### MMAE Edit

| 模型 | 有效音频 | IFR ↑ | CR ↑ | EMR ↑ |
| --- | ---: | ---: | ---: | ---: |
| Base | 20/20 | 43.17% | 47.48% | 5.00% |
| 复制源音频 | 20/20 | 29.67% | 93.61% | 5.00% |
| A，原生 T2A | 19/20 | 36.50% | 49.44% | 0.00% |
| B，T2A + 0.1 恢复辅助 | 19/20 | 39.33% | 60.36% | 5.00% |

表中保留官方 20 条、失败计零口径。两臂各有 462 份有效票，每条成功样本的所有 Rubric 均有三份有效票，评分无传输错误。两组共同出音的 18 条中，B 相对 A 的 IFR、CR、EMR 分别变化 +1.76［−11.48, +15.74］、+12.13［+0.37, +26.39］、+5.56［0.00, +16.67］个百分点。官方 20 条口径下，CR 仍上升 +10.92 个百分点，区间为［−0.08, +24.00］，下界略低于零。EMR 的变化来自一条样本。配对区间以独立音频为单位作 5,000 次 bootstrap。

B 成功生成了 A 的失败样本 `69e897fc1e675a73b8e1a41c`。B 在另一条 `69e8981d1b20a5f95709b3bc` 提前输出 Reconstruction EOS，A 成功。两组都保留了失败记录。 [MMAE 逐项结果](results/t2a_restoration_aux_v1/edit_results.json) · [失败及分母敏感性](results/t2a_restoration_aux_v1/paired_audit.json)

#### 与纯恢复训练对照

在相同 100 条 AudioCaps 上，B 的 CLAP 比历史双监督纯恢复高 +0.0535［+0.0190, +0.0883］，KL 低 −0.6792［−1.0471, −0.3279］。在共同出音的 19 条 MMAE 上，B 与历史双监督纯恢复的 CR 差为 −1.54［−10.21, +7.04］个百分点。历史训练同时改变 T2A 曝光、恢复损失权重及 FSDP 拓扑。当前 A/B 对照支持内容保留的正向信号，指令执行、出音稳定性和纯文本生成收益仍需更大独立样本验证。 [历史逐样本配对](results/t2a_restoration_aux_v1/paired_audit.json)

#### 独立 MMAE 扩展验证

固定上一轮的 A、B 终点与推理协议，使用相同冻结 MMAE 版本下另外 60 条环境声编辑。预先按 Add、Remove 和其他编辑各取 20 条。沿用单任务、单音源和 0.5–20 秒筛选，并按固定 seed 排序。按 ID 和音频文件 SHA256 排除前一轮 20 条、2,048 条训练样本及本轮重复项。文件 SHA256 可检出字节相同的音源。

两组共享编解码器、源 Token、编辑前缀、时长及逐样本 seed。沿用 Qwen3-Omni FP16 和同样的 MMAE Rubric 判分参数。报告整体及分项的出音覆盖，并对 IFR、CR、EMR 分别给出官方失败计零和共同出音的配对区间。按三类任务等额抽样，因此整体均值对应这个诊断集的组成。结果在独立服务器目录 `~/Reca-Audio/UniAudio/posttrain/t2a_restoration_aux_edit_extension_v1` 留存。 [评测入口](../MMAE/run_edit_extension.sh) · [配对分析](../MMAE/report_edit_extension.py) · [冻结清单](results/t2a_restoration_aux_edit_extension_v1/editor.jsonl) · [筛选与哈希回执](results/t2a_restoration_aux_edit_extension_v1/selection.json)

60 条扩展评测于 2026 年 12 月 10 日 06:16（北京时间）完成。复核了 60 个源音频的 SHA256、两组各 57 个原始与评分 WAV 的 SHA256，以及评分音频与参考的逐样本帧数。可解码的样本各有三份有效票对应每条 Rubric。A、B 各保留全部 460 条 Rubric 记录，有效票分别为 1,326 和 1,311，分别有 18 和 23 条 Rubric 对应出音失败而无票。两组各失败 3 条，失败 ID 完全不同，共同出音 54 条。原始 Rubric 回答与生成音频留存于服务器。 [评测回执](results/t2a_restoration_aux_edit_extension_v1/judge/summary.json)

下表为官方失败计零口径。指标为百分比，差值和 95% 配对 Bootstrap 区间为百分点，重采样单位为源音频。

| 操作 | A / B 出音 | IFR A → B | IFR 配对差［95% CI］ | CR A → B | CR 配对差［95% CI］ | EMR A → B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 整体 | 57/60 · 57/60 | 45.81 → 41.75 | −4.06［−13.17, +5.36］ | 46.44 → 67.00 | +20.56［+11.21, +30.02］ | 1.67 → 5.00 |
| Add | 19/20 · 20/20 | 27.17 → 26.17 | −1.00［−15.00, +12.50］ | 44.01 → 69.85 | +25.83［+12.52, +39.12］ | 0.00 → 0.00 |
| Remove | 18/20 · 19/20 | 68.25 → 63.67 | −4.58［−20.42, +11.67］ | 48.38 → 70.39 | +22.01［+6.60, +39.04］ | 5.00 → 15.00 |
| 其他编辑 | 20/20 · 18/20 | 42.00 → 35.42 | −6.58［−24.92, +10.50］ | 46.92 → 60.75 | +13.83［−4.08, +31.00］ | 0.00 → 0.00 |

- **内容保留收益复现。** 共同出音的 54 条上，B 的 CR 提升 +20.97［+13.24, +28.91］。29 条改善、20 条持平、5 条下降。固定 Add、Remove 和其他编辑各 20 条进行分层 Bootstrap，官方口径的 CR 区间为［+11.45, +29.92］。两种分母和抽样方式的结论一致。
- **Remove 的执行仍是疑点。** 共同出音的 17 条 Remove 上，CR 提升 +15.81［+3.85, +29.05］，IFR 下降 −11.27［−25.49, +2.94］。其中 4 条同时出现 CR 上升和 IFR 下降，1 条两项均上升。这个观察提示应检查目标声是否残留，自动分数无法直接判定残留或源音频过度复制。优先试听删除笑声、驶过车辆和结尾人声三例，逐条分开判断目标删除与背景保留。候选 ID 和分数见敏感性分析。
- **整体编辑成功仍缺乏充分证据。** B 的 EMR 由 1/60 升到 3/60。新增两条均为 Remove，一条属于两组共同出音，另一条为 A 没有出音。整体 EMR 配对差 +3.33［0.00, +8.33］。分项为 20 条的小样本诊断，区间未作多重比较校正。

本轮以相同 T2A 曝光下的 A/B 权重检验音频条件下的编辑迁移。它在新样本上确认恢复辅助监督能提高源内容保留，同时留下了纯文本 T2A 收益和编辑指令执行两个待验证问题。最有判别力的后续检查是对已生成的 Remove 案例做配对试听，分别评价目标声残留和非目标声损伤。 [完整指标与逐样本差值](results/t2a_restoration_aux_edit_extension_v1/edit_extension_results.json) · [分母敏感性与试听候选](results/t2a_restoration_aux_edit_extension_v1/paired_sensitivity.json)

### 恢复源流消融

复用 A（原生 T2A）和 B（T2A + 双流恢复辅助）的终点。C 的恢复条件只保留低通 Reasoning Token 内容，D 只保留低通 Reconstruction Token 内容。两臂都使用 B 的八种恢复指令、原始双流目标和 `0.1 × (L_R + L_S)`。槽位、两段源 BOS/EOS、RoPE 位置、模态路由与监督边界沿用 B；被消融段的有效载荷替换为合法零号 Codec 占位，并从理解专家、共享主干及生成专家的因果注意力键中屏蔽。源段长度仍可见。实际比较的是两个 Codec 流的贡献，每个流都可能携带语义与声学信息。

C、D 使用相同原始 ep3、四张 V100、2,048 条有序 AudioCaps、有效 batch 8、256 更新、FP16 和 AdamW `2e-5`，裁剪阈值为 1。仅更新 Audio Generation Expert、Projection、Decoder 和 Audio Head。复用 A/B 的原生 T2A 批次哈希并核对每步目标 Token 计数。Smoke 先跑一步，重新加载已提交的模型、AdamW、GradScaler 和 RNG 后跑第二步，再核对冻结参数和 checkpoint SHA256。两臂都通过后才从原始 ep3 开始正式训练。正式诊断点是 1、64、128、192、256 次更新，记录拆分后的任务梯度、余弦、加权恢复梯度范数、模块参数漂移、裁剪、两段 NLL 和目标段首码本 BOS/EOS 预测。历史 A/B 的逐阶段 NLL、整体梯度与终点保持原有口径。

评测沿用 100 条 AudioCaps 开发集和两套独立 MMAE 样本（20 + 60），并复用 A/B 已验证结果。独立恢复采用此前冻结的 20 条低通音源。Base 与四个训练组分别评联合源流、只见 R′、只见 S′，记录两阶段 teacher-forced NLL、自由生成覆盖率和原始波形对齐后的 Log Spectral Distance（LSD）。MMAE 同时报官方失败计零和共同出音口径，按源音频作 Bootstrap，列出 Remove 中 CR 上升而 IFR 下降的试听案例。T2A 的 FD 是集合级估计，配对区间用于可逐样本计算的 CLAP 与 KL。

所有训练组同时与原始、未经 post-training 的 `llm_ep3`（Base）做同清单、同协议逐样本配对。A 是原生 T2A 后训练控制，用来估计加入恢复监督的额外变化，Base 用来估计相对原始模型的变化。两种参照同时保留。可复用通过清单、seed、生成前缀及评分配置核验的历史 Base 结果。 [Base 补评入口](run_restoration_base.sh) · [已核验的同集对照](results/t2a_restoration_streams_v1/evaluation/base_comparison.md)

服务器训练和评测目录分别为 `~/Reca-Audio/UniAudio/posttrain/t2a_restoration_streams_v1` 和 `~/Reca-Audio/UniAudio/posttrain/t2a_restoration_streams_eval_v1`。 [训练入口](run_restoration_streams.sh) · [评测入口](run_restoration_streams_evaluation.sh) · [独立恢复实现](evaluate_restoration_streams.py)

两组均通过两步 Smoke 和从第 1 步恢复测试。首步原生 T2A 的 3,376 个 Reasoning 与 8,152 个 Reconstruction Token，以及对应 NLL，和 A/B 一致。扰动被遮蔽槽位时两组的目标 logits 最大变化均为 0；开放遮蔽时 C 和 D 分别变化 12.832 和 8.307。首步加权恢复梯度与 T2A 梯度的范数比分别是 0.547 和 0.640，余弦分别是 +0.351 和 +0.304。两组均保持 GradScaler 128。独立恢复入口已在一个冻结样本上验证三种源条件可通过训练前缀对齐、Teacher Forcing 和原生 KV 自由生成。正式结果单独归档。 [训练 Smoke](results/t2a_restoration_streams_v1/smoke_verified.json) · [独立恢复 Smoke](results/t2a_restoration_streams_v1/heldout_smoke_verified.json)

C 和 D 均完成 256 次更新、2,048 次原生 T2A 曝光和 2,048 次恢复曝光。与 A/B 的原生 T2A 批次、逐更新目标 Token 分母和冻结参数摘要匹配。每组终点的 4 个分片均已校验 SHA256。四组训练全程 GradScaler 为 128，均触发 256 次梯度裁剪。C、D 单卡训练 allocated 峰值均约 14.06 GiB。 [终点核验](results/t2a_restoration_streams_v1/formal/verified.json) · [训练轨迹](results/t2a_restoration_streams_v1/formal/training_diagnostics.json)

| 组别 | T2A R / S NLL | 恢复 R / S NLL | 裁剪前梯度范数中位数 |
| --- | ---: | ---: | ---: |
| A · 原生 T2A | 4.780 / 5.916 | — | 3.166 |
| B · R′ + S′ | 4.786 / 5.913 | 4.638 / 5.747 | 3.721 |
| C · R′ | 4.786 / 5.913 | 4.646 / 6.015 | 3.705 |
| D · S′ | 4.787 / 5.912 | 4.857 / 5.602 | 3.709 |

NLL 为最后 32 次更新按各段监督 Token 数加权的训练值。C 的目标 Reasoning NLL 接近 B，目标 Reconstruction NLL 上升。D 的目标 Reasoning NLL 上升，目标 Reconstruction NLL 下降。各组分别在自己的恢复条件下测量，这一读数支持在独立音频上进一步查看两条源流各自帮助预测的目标段。C/D 从首步到终点的梯度探针中，T2A 与恢复余弦分别由 +0.351/+0.304 变为 +0.757/+0.736，加权恢复梯度与 T2A 梯度的范数比从 0.547/0.640 降至 0.242/0.245。两个终点音频头的每参数漂移 RMS 约为 `5.5e-4`，其余三个生成模块约为 `2.6e-4` 至 `2.8e-4`。这些是固定曝光窗口的训练诊断。迁移与过度复制需要用独立恢复、T2A 生成和 MMAE 分项验证。

首次评测在 360 条 C/D 自回归记录写完后，因加载旧版 Teacher Forcing 模块而中止。恢复时绑定与历史 A/B 字节一致的评测模块，核对两个清单、终点导出摘要及各分片音频 Token 的覆盖，再复用原生成记录并补齐 Teacher Forcing。首次日志留存于服务器 `first_attempt/`。 [恢复评测源码哈希](results/t2a_restoration_streams_v1/evaluation_recovery_source.sha256)

五组同协议评测已完成。MMAE 60 条中，B 的 CR 相对原始 Base 提高 17.47 [+7.60, +27.38] 个百分点，整体 IFR、EMR 区间均包含零。独立恢复中，B、C、D 相对 Base 的双流输入 LSD 均降低。四个训练组在 AudioCaps 开发集上的 CLAP 点估计均低于 Base，配对区间均包含零。 [五组评测总表](results/t2a_restoration_streams_v1/evaluation/base_comparison.md)
