# A1 联合条件下的六权重 Audio Edit 迁移评测

## 固定协议

直接复用 `evaluate_joint_edit.edit_and_trace(..., joint=True)`。编辑文本和 4× 低通源音频在同一次 Qwen Thinker 调用中编码，冻结投影输出进原 DiT 条件接口，低层 Mel 来自原始源音频。Pool4 仅代表历史训练方法，六臂推理均采用标准 A1。使用锁定的 120 条清单、44.1 kHz、逐条 seed、fp16、CFG=7 和 100 步 RF Euler。仅在现有 Base 实例内严格加载 DiT 权重。Qwen、VAE、Mel 与投影继续使用该实例的参数。

六组从既有 A0 协议读取具体路径。核验 checkpoint 全 SHA256、体积、保存 contract、schedule SHA、真实任务曝光、训练部署提交及初始 Base/配置文件哈希。初始化以训练归档的输入哈希验证。导出 DiT 参数名和形状摘要并逐组 strict load。不可用组记录缺失原因，其他有效组继续，基线组不可用时停止正式对照。Mix、Pool4 与 Text-only slot 对齐历史 schedule，文本槽实际只有 3536 次有梯度的 T2A 样本。

## 实施步骤

- 新增 `evaluate_joint_weights.py`、`report_joint_weights.py` 和 `run_joint_weights.sh`，输出使用 `runs/Benchmark/output/AudioEdit_joint_weights_v1/`。单测覆盖逐样本差的缺值和配对标识。
- 核验 A0 六组和 Base A1 协议、manifest、评分摘要以及全部 WAV 的帧数、seed 与 SHA256。Base A1 额外检查逐条模态证据与源波形和 Mel 指纹，小规模 Base A1 PCM 与归档逐点相等后复用。新生成逐例比较联合投影和原始 Mel 哈希。
- 用一对 GPU 完成逐组加载与 Add smoke，Base 另检查 Remove，并核对冻结条件是否一致。使用三对 GPU 按样本分片，各分片顺序加载有效模型，不产生合并 checkpoint。五个新组共 600 条，约 2.16 GiB WAV。按之前速度估算，校验、生成与评分约 90–105 分钟。预留约 2.64 GiB 并检查家目录 400 GiB 上限。
- 评分沿用 AudioEdit 规则。A1 做 Pure、T2A、Mix、Pool4、Text-only slot 各自对 Base，另做 Mix 对 T2A、Mix 对 Text-only slot、Pool4 对 Mix。配对输出同权重 A1−A0，以及这些差值再减去 Base 或 matched comparator 的变化量。按同源组重采样 10,000 次，报告 95% CI。
- 以编辑成功、内容保留、联合达标和两种输入干预为主，补充背景相似度与编辑失败且更接近源的复制诊断。报告限定于机器评分及这批 held-out 样本。
