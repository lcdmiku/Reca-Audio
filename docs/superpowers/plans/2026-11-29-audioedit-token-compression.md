# Audio Edit 音频 token 压缩消融

## 条件路径和验证假设

`evaluate_split_edit.py` 分别调用原生 Edit 文本路径和 4× 低通音频路径。两路取 Thinker 倒数第二层，经同一冻结 RMSNorm 和 2048→768 投影。从音频路选取实际 `<|AUDIO|>` payload token 后，在其与文本拼接前压缩。原始源音频继续走原生 Mel 路径，DiT Cross-Attention 使用更新后的有效 mask。Qwen 各自的序列位置编码已由各自的前向应用，DiT 跨注意力沿用既有位置处理。

将 250 个有效音频 token 按时间连续、均匀分组，全部覆盖。B1、B2/B3、B4 分别对每组 2、5、10 个 token 计算均值，FP32 累计后转回原 dtype。先平均，再乘 λ，再把音频 token 写入原生文本有效前缀右侧。无额外归一化。重复使用每条样本同一次提取的文本、音频和 Mel 张量。B0 使用恒等池化，与归档 λ=0.5 的条件哈希及 smoke 解码波形校验后复用其 120 条生成与分数。

| 实验 | 音频 token 数 | λ |
|---|---:|---:|
| B0 | 250 | 0.5 |
| B1 | 125 | 0.5 |
| B2 | 50 | 0.5 |
| B3 | 50 | 1.0 |
| B4 | 25 | 1.0 |

B0→B1→B2 在固定权重下测压缩的复合效应，包括有效 token 数、时间分辨率、局部变化与向量幅度。B2→B3 在 50 个 token 下测缩放。B3→B4 在 λ=1 下再次改变分组宽度。压缩后将每个组均值扩回其原时间范围，只用于诊断。报告压缩前、压缩后和缩放后 RMS / 总 L2，及扩回后相对残差、保留的平方 L2 比例和组均值余弦。这个比较量化特征变化，保留收益依照实际编辑评分判断。

## 最小改动

- 在 `runs/Benchmark/AudioEdit/evaluate_split_edit.py` 将上一轮单样本融合包装成可复用的条件会话。原入口仍走相同的计算和权重，缓存仅在单样本会话内存活。
- 新增 `runs/Benchmark/AudioEdit/token_pool.py` 及 `tests/test_audioedit_token_pool.py`。单元测试检查时间方向、完整覆盖、等权均值、恒等配置及诊断统计。
- 新增 `runs/Benchmark/AudioEdit/evaluate_token_pool.py` 与 `run_token_pool.sh`。明确分开 `smoke` 和 `formal`，沿用原有编辑生成和评分模块。`report_split_edit.py` 的源复制诊断接受本轮组名和归档别名。
- 输出使用 `runs/Benchmark/output/AudioEdit_token_pool_v1/`。保存逐样本音频、配置、条件检查、压缩统计及配对分数。A0、A1、B0 引用既有归档。所有臂采用相同的 120 条 manifest、Base、seed、原始 Mel、4× Qwen 低通、CFG=7、100 步 RF Euler 和精度。

## 验证与资源

先运行 CPU 单元测试。GPU smoke 用同一条 Add 生成 B0–B4，逐项检查文本、Mel、音频输入哈希、前缀顺序、mask、压缩统计及 B0 归档波形。增加一条有独立源音频的 Remove 样本检查 B0 与 B4，验证池化对不同内容同样覆盖完整时长。Smoke 使用一对空闲 V100，预计 5–8 分钟。Smoke 完成后停在批准点。

正式阶段在获批后分三组样本 shard，使用至多三对空闲 V100。每条样本一次条件提取，按原顺序输出 B1–B4。480 条新增音频预计约 1.8 GiB，预留 3 GiB，预计生成与评分合计约 70–85 分钟，具体依可用 GPU 和占用。完整性验证通过后复用既有机器评分、编辑失败源复制诊断以及以源组做 10,000 次的配对 Bootstrap。所有 B 组与 A0、A1 和 B0 对照，另报告固定 λ 或固定 50 token 的相邻对比。读数并列报告 Edit、Preservation、Joint、两个输入干预与音质代理。
