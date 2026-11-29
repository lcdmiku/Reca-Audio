# Audio Edit 时间压缩机制消融

**目标**　在冻结的 Base 上使用同一批文本、音频和 Mel 条件，检验 50 个音频 token 时均值池化、中心采样和恢复特征幅度分别带来的变化。

## 条件与统计

现有 `evaluate_split_edit.py` 在冻结的 OmniConditioner 投影后提取 250 个有效音频 payload，再写到原生 Edit 文本 token 之后。沿用这个注入点、原始 Mel、两次独立 Thinker、音频 4× 低通和原 CFG/RF Euler 路径。各组使用 λ=0.5，保留原生文本前缀与有效 mask。Qwen 在原始 250 token 上进行位置编码；DiT 按现有 cross-attention 路径消费选出的 context。

| 条件 | 有效音频 token | 操作 |
|---|---:|---|
| C0 | 250 | 恒等，引用 B0 |
| C1 | 50 | 等宽连续五 token 平均池化，引用 B2 |
| C2 | 50 | 保留索引 `2, 7, …, 247` 的原始 token |
| C3 | 50 | C1 结果乘一个冻结的正全局标量 |

先在同一锁定 120 条清单上只提取冻结条件，逐条核对 C0、C1 与 B0、B2 的融合哈希。将 C0 和 C1 各自的全部有效 token 展成集合，逐 token 计算跨 768 维 RMS。冻结系数为两集合的中位数之比，应用在 λ 之前。校准使用评测输入的无标签特征，只做一次并记录清单、部署版本和系数，任何正式生成与评分均在冻结之后。C3 的时间信息诊断同时报告池化本身的残差和缩放后的残差，避免把幅度差当作信息恢复。

## 实施与验证

- 在 `runs/Benchmark/AudioEdit/token_pool.py` 加确定性中心采样、逐 token RMS 和全局中位数校准。扩展 `tests/test_audioedit_token_pool.py` 覆盖采样逐值相等、跨样本同一标量和幅度／方向不变量。
- 对 `evaluate_split_edit.py` 增加仅提取条件的入口，复用原生 Edit metadata 和同一份逐样本条件会话。模型与训练通路保持现状。
- 新增 `evaluate_compression_mechanism.py` 与 `run_compression_mechanism.sh`。按单元测试、冻结校准、实际 100 步 smoke、正式评测的顺序执行。Smoke 用同一 Add 生成四臂，校验 C0/C1 解码波形与历史一致、C2 逐值保留中心 token、C3 方向与 C1 一致及三组 50 token mask 相同。
- 使用 `runs/Benchmark/output/AudioEdit_compression_mechanism_v1/`，C0/C1 引用旧目录。C2/C3 各新增 120 条。校准和 smoke 使用一对 V100，正式生成使用三对，预计总计 40–50 分钟。约 0.9 GiB 音频，预留 2 GiB。
- 沿用现有 120 条评分和按源组 10,000 次配对 Bootstrap。主对比 C2−C1、C3−C1，另报告 C2−C0、C1−C0、C3−C0 和 C3−C2。保留逐样本 RMS／L2／余弦／展回残差、分布分位和条件证据，并行报告编辑、内容保留、联合与两种输入干预。

C1/C3 在固定池化方向下检验幅度。C1/C2 在固定 token 数下检验处理方式，均值与采样还会改变方向及能量。C0/C2 保留被选位置的原始特征，但同时移除了其他位置和相应信息。后两组对照的因果解释依这些边界。
