# UniAudio 2.0 开发集跨模态诊断

使用冻结开发集的 100 条环境声和 60 条音乐配对。两份 checkpoint 共用同一批离线 Codec tokens。固定源码 revision `dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c`，使用 V100 FP16、math SDPA 和无梯度前向。运行顺序为缓存核验、每域小样本源码对照、两份 checkpoint 完整诊断、聚合与图表。

## 上游路径

- `llm_utils/task_definition.py` 中 TTA/TTM 定义为 Caption、Reasoning、Reconstruction，监督后两段。`reason_to_semantic` 定义为 Reasoning、Reconstruction，监督 Reconstruction。公开格式字典明确了段顺序和监督段，无法据此确认训练数据中的 Prompt 实例和各任务采样量。
- `evaluation/audiogen_task.py` 与 `musicgen_task.py` 的推理前缀是任务 Prompt 加有边界的 Caption。自由生成先产生 Reasoning，再以 Reasoning EOS 切换到 Reconstruction。切换后采样屏蔽 Reasoning 词表。教师强制的匹配联合组使用真实 Reasoning，因此是 oracle 条件。
- `llm_models/model_new.py` 的 Stage3 把每个音频时间步的八个 codebook embedding 求和后经过理解专家。文本词嵌入旁路该专家。共享 Backbone 对整段做因果注意力。送给生成专家的输入只保留音频位置的 Backbone 输出，最终把文本位置换回共享主干输出。局部解码器的入口依次是前一全局位置的投影和当前目标帧已知的前七个 codebook embedding。第八个 codebook 只作为标签出现。
- 模态 Mask 决定 embedding 与专家路由，和注意力 Mask 含义不同。无 KV cache 的前向使用因果注意力。研究对照会在相同位置屏蔽内容，保留段长度、边界及绝对位置。被屏蔽的位置仍占据因果序列。

## 样本级对照

| 条件 | 构造 |
|---|---|
| 联合匹配 | 官方 TTA/TTM 段顺序，输入真实 Caption 和 Reasoning |
| 仅 Caption、仅 Reasoning、无内容条件 | 固定槽位和边界，将对应内容位置的九个流掩码设为零 |
| Caption 不匹配、Reasoning 不匹配 | 逐一替换对应模态。优先从同域不同来源选内容长度相同的 donor，长度不同用均匀最近邻适配并记录 |
| Reasoning 时间打乱 | 固定样本种子的无放回整帧置换，保留八个 codebook 的同步关系 |
| Reasoning 局部遮蔽、均匀遮蔽 | 在中心连续遮蔽或均匀遮蔽同样数量的约 25% 帧 |
| 格式对照 | 按已注册的 `reason_to_semantic` 去掉前面的 Caption 段和任务 Prompt，报告与固定槽仅 Reasoning 的差异 |

除格式对照外，所有组对同一目标使用相同绝对预测位置、相同 Reconstruction 全局历史与帧内已知 codebook。记录每帧和每 codebook NLL、全词表 NLL、按生成词表归一化的 NLL、相对于联合匹配的同位置 JS 和余弦，并直接比较仅 Caption 与仅 Reasoning。EOS/BOS 不进入重建目标分母。单列目标首帧、早期帧和后续帧，评估真实历史对条件差异的压缩。

局部性分析按相对时间把 Reconstruction 帧映射到被遮蔽的 Reasoning 时间窗，比较窗内与窗外的 NLL 增量，并与同遮蔽量的均匀遮蔽对照。窗内影响更强可以支持时间局部依赖，无法区分事件顺序与可直接复制的声学信息。

## 表示与统计

三个模态独立输入，共用任务头和一个 Reconstruction BOS 读出锚点。对各自有效的内容 token 平均池化，边界、Prompt 与锚点排除在内容池化外。比较原始 embedding、路由后 Backbone 输入、28 个 Backbone block、最终归一化及实际局部解码入口。理解专家只统计两种音频输入，明确文本没有该节点。

按全体和分域计算匹配／不匹配余弦、各模态分别减去域内均值后的中心化余弦、双向 Recall@1/5 和 MRR。以源音频 ID 为配对真值，保留逐样本排名。条件效果使用逐样本差值及按来源组的 bootstrap 95% CI。

小样本先比较独立读出与官方 `Model_stage3.forward` 的 Reconstruction logits。再改动末尾目标 token，核对较早输出满足因果不变性，并检查所有同槽条件的目标和预测位置一致。正式输出记录权重及 manifest 哈希、token 摘要、逐层向量与聚合指标、逐样本条件指标及趋势图。Teacher Forcing 的分数只能反映给定真实历史的条件利用。

## 复跑入口

保留原开发清单行序，选出 `domain` 为 `sound` 或 `music` 的行写入 `cache/full.jsonl`，并把原开发清单的 SHA256 写入 `cache/source.sha256`。本次以奇偶行划成两片，经 `run_base_stage.py encode --task reconstruction` 输出为 `cache/shard_0` 与 `cache/shard_1`。每片保留原清单、Codec 摘要、两路 token 和状态。

`crossmodal_diagnostics.py` 使用 `--upstream`、`--checkpoint`、`--config`、`--manifest cache/full.jsonl`、`--cache cache` 和独立的 `--out`。先加 `--smoke-per-domain 2` 验证，再使用同参数运行完整集。发布权重的 `sha256.log` 放在权重同目录，两份 checkpoint 共用 HF revision `29690cd7c4ca26050b8199a17a831f66a9376f54` 和相同的发布 YAML。输出存有逐 sample NLL、JS、位置余弦和池化向量。最后使用 `report_crossmodal.py --ep2 EP2_DIR --ep3 EP3_DIR --out REPORT_DIR` 生成逐层检索、配对统计与图表。
