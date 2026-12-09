# UniAudio 2.0 跨模态与生成条件诊断

## 结论

两份 checkpoint 都能利用真实 Reasoning Tokens 降低 Reconstruction Token NLL，而且对这些 token 的身份、时间顺序和局部遮蔽敏感。Reasoning 与文本的检索优势主要来自环境声，在音乐子集上，后层 Reconstruction 表示的检索更好。现有证据支持音频条件有训练信号，也显示重建目标可能强化时间局部依赖。纯文本自由生成的迁移效果仍待验证。

## 数据、执行与源码对照

- 使用冻结开发清单中的 100 对环境声、60 对音乐。160 个独立来源，两份权重复用完全相同的 Caption 与离线 Audio Tokens。按原始来源分组做 4,000 次配对 bootstrap。输入保留音频和两路 token 的 SHA256。
- 两份 checkpoint 都在 V100 FP16 上先完成 4 条 smoke，再各完成 160 条。诊断读出的重建目标与官方 `Model_stage3.forward` 一致。最大逐 logit 绝对差为 ep2 0.02368、ep3 0.02539。改动最后一帧目标后，较早目标 logits 的最大变化为 0。峰值分配显存均约 19.29 GiB。
- 官方 TTA/TTM 前缀是任务 Prompt 与 Caption，自由生成先走 Reasoning，再走 Reconstruction。`reason_to_semantic` 的任务字典注册了两段音频和仅 Reconstruction 的监督。本实验的联合组以真实 Reasoning 代替当前模型自行生成的 Reasoning。其他组在固定的段位置干预内容，并保留相同的全局 Reconstruction 历史和帧内已知 codebook。
- 音频时间步的 codebook embedding 经理解专家进入共享 Backbone，Caption 使用文本嵌入旁路。据此在理解专家输出仅比较两种音频表示。文本与音频在原始 embedding、路由后 Backbone 输入、28 个 Backbone block、最终归一化和局部解码器入口做比较。模态 Mask 决定专家路由，时间注意力遵循因果顺序。 [官方任务格式](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_utils/task_definition.py) · [官方模型前向](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_models/model_new.py#L402)

详细条件构造、边界、Mask 与复跑命令见 [实验协议](crossmodal_protocol.md)。

## 逐层语义对齐

下表为 Backbone 第 28 层的 Caption → Audio 中心化检索。Margin 表示匹配余弦均值减去不匹配均值。全层、原始与中心化、双向 Recall@1/5 和 MRR 均保存在结果 JSON。

| 模型 | 范围 | Reasoning Margin | Reconstruction Margin | Reasoning R@5 | Reconstruction R@5 |
|---|---|---:|---:|---:|---:|
| ep2 | 全部 | 0.0761 | 0.0696 | 21.88% | 11.88% |
| ep3 | 全部 | 0.0801 | 0.0741 | 21.25% | 15.00% |
| ep2 | 环境声 | 0.1066 | 0.0786 | 46.00% | 15.00% |
| ep3 | 环境声 | 0.1102 | 0.0845 | 45.00% | 16.00% |
| ep2 | 音乐 | 0.0411 | 0.0695 | 25.00% | 26.67% |
| ep3 | 音乐 | 0.0439 | 0.0741 | 21.67% | 26.67% |

原始 embedding 的配对区分度接近零。以 ep3 第 28 层为例，Reconstruction 的原始匹配余弦 0.4045 高于 Reasoning 的 0.3408，但不匹配余弦也分别高达 0.3891 和 0.3197。结合配对 margin 和检索，比单看正样本余弦更能判断语义区分。在局部解码入口，跨样本内容池化时 ep3 Reasoning 的 R@5 为 25.00%，Reconstruction 为 15.00%。改用共同 Reconstruction BOS 锚点读出后，两者缩至 12.50% 和 10.63%。这表明结论受读出位置影响。

[逐层趋势图](crossmodal_dev_v1/layer_alignment.png)

## 生成条件利用

固定目标和历史，按 Reconstruction 推理词表归一化的样本平均 NLL，单位为 nats/token。联合组有真实 Caption 与真实 Reasoning。无内容组保留任务 Prompt、段边界和绝对位置。替换在同域不同来源内进行，Caption 与 Reasoning 分别有 131 和 154 个等长 donor，其余按固定规则适配并留痕。

| 条件 | ep2 | ep3 |
|---|---:|---:|
| 联合匹配 | 6.0237 | 6.0168 |
| 仅 Caption | 7.8323 | 7.7872 |
| 仅 Reasoning | 6.0819 | 6.0742 |
| 无内容条件 | 7.7627 | 7.7317 |
| 联合中换错 Caption | 6.0269 | 6.0199 |
| 联合中换错 Reasoning | 7.1703 | 7.1626 |
| 联合中打乱 Reasoning | 6.5363 | 6.5283 |
| 联合中局部遮蔽 Reasoning | 6.5427 | 6.5387 |
| 联合中均匀遮蔽 Reasoning | 6.4634 | 6.4624 |
| 注册 `reason_to_semantic` 段顺序 | 9.0185 | 9.0457 |

- **匹配 Reasoning 的收益稳定。** 联合减仅 Caption 的 NLL 差为 ep2 −1.809［−1.887，−1.733］，ep3 −1.770［−1.846，−1.697］。换错 Reasoning 后，两者 NLL 均上升约 1.146。Caption 与 Reasoning 对同一目标位置的预测分布 JS 分别为 0.2938 和 0.2899。以联合组为参考，ep3 仅 Caption 的局部解码种子余弦为 0.513、JS 0.295，错 Reasoning 对应 0.808、JS 0.203。
- **Caption 有小幅边际作用，域间效应方向不同。** 与仅 Reasoning 相比，匹配 Caption 使联合 NLL 下降 ep2 0.058［0.047，0.070］、ep3 0.057［0.046，0.069］。仅 Caption 对无内容条件在音乐上改善约 0.153，在环境声上变差约 0.18–0.20。两份 checkpoint 的目标首帧上，Caption 对无内容条件仍有约 0.13 的 NLL 改善。该对照衡量固定槽位下的 Reconstruction 预测，官方纯文本推理会先生成 Reasoning。
- **任务格式的效应大于两份 checkpoint 的差异。** 省略任务 Prompt 与整个 Caption 槽，仅按注册 `reason_to_semantic` 段顺序打包时，NLL 较固定槽位仅 Reasoning 高 2.937（ep2）和 2.972（ep3）。这里同时改变了段结构、边界前缀和绝对位置，公开任务字典也未提供全部训练 Prompt 实例。两份 checkpoint 的错 Reasoning 代价之差为 −0.0009［−0.0029，0.0012］，现有数据支持两者表现出相近的条件依赖。

[条件效应和 95% 区间图](crossmodal_dev_v1/condition_effects.png)

## 声学捷径与后训练选择

时间打乱使两份模型的 NLL 都上升约 0.51。连续遮蔽比同量均匀遮蔽多增加 ep2 0.079［0.066，0.092］、ep3 0.076［0.064，0.089］。连续遮蔽在其对应输出时间窗内的代价比窗外高 ep2 0.118［0.093，0.143］、ep3 0.119［0.094，0.144］。这支持局部时间信息被利用。实验仍无法分离局部事件顺序、节奏与更细的声学编码，也未测量模型自行生成 Reasoning 时的条件分布。

后续若做最小模块实验，优先保留共享 Backbone、音频 Embedding 和 Understanding Expert，先单独更新 Generation Expert 的小型适配器，再以同预算的仅局部解码入口投影适配器做独立对照。理由是环境声的文本检索优势已在共享主干后层形成，而同一重建位置的条件变化在局部解码入口几何差异更大。生成专家也处理 Reasoning 历史，后续要同时跟踪纯文本自回归的两路生成，以及同预算 T2A-only 对照。模块选择是由当前诊断提出的待验假设。两份 checkpoint 的 Base 取舍需要依靠独立开发集的自由生成与理解评测。

本轮只进行了冻结前向和离线分析。完整实验配置与逐层数值见 [metrics.json](crossmodal_dev_v1/metrics.json)，两组配对差值见 [paired_checkpoint_effects.json](crossmodal_dev_v1/paired_checkpoint_effects.json)。服务器 `/home/linchudeng/Reca-Audio/UniAudio/diagnostics/crossmodal_dev_v1/` 保存每个 checkpoint 的 `samples.jsonl`、`representations.npz` 和日志，`report/` 保存逐样本检索排名。
