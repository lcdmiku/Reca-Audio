# Audio Edit 独立 Qwen 条件推理消融

沿用 Base、120 条锁定清单、原始 Mel、CFG=7、100 步 RF Euler、fp16 与历史逐样本 seed。A0/A1 的生成及逐样本分数均复用归档，下游仅新增配对估计。前向通过独立评测入口注入融合。

- 文本路完全沿用原生 Edit。独立音频路使用已存在的重建模板和 16→4→16 kHz 低通。Qwen 的倒数第二层在各自序列中完成位置编码，音频路仅保留实际 `<|AUDIO|>` token。在冻结的 RMSNorm 和 2048→768 投影之后融合。保留原生文本 token，将缩放后有效音频 token 写入右侧 padding，并更新有效 mask。DiT 的条件 Cross-Attention 不对 context 加新 RoPE。λ=0 完全沿用文本条件，使零向量不参与 softmax。
- 对同一源组的 Add、Remove、换指令、换源核对原生和融合的两路 hidden shape、raw／projected RMS、成对池化 cosine、mask 和 Mel。实际跑 100 步的 λ=0，与已验证 A0 的解码波形逐点比较。对三个非零 λ 逐一生成 smoke，检查投影向量、mask 和生成是否有限。
- 正式新增 λ=0.25、0.5、1.0 各 120 条，若 λ=0 验证通过则复用 A0 全部数据。评分复用 AudioEdit 工具，预定每个 λ 对 A0/A1 及 λ 间相邻对比。主表并列编辑、保留、联合达标和两个输入干预，使用源组配对 bootstrap。
- 入口为 `runs/Benchmark/AudioEdit/evaluate_split_edit.py` 与 `run_split_edit.sh`。产物独立存于 `runs/Benchmark/output/AudioEdit_split_qwen_v1/`。试跑使用 GPU 1、2，正式三个 λ 可使用三对空闲 V100 并行。预计 WAV 共约 1.3 GiB，预留 3 GiB 持久磁盘。按历史每条约 22 秒，三对并行约 50–65 分钟。
