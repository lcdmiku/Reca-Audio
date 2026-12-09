# UniAudio 2.0 本地 Base 评测预检和 Smoke

## 服务器数据与环境

服务器正式清单位于 `/home/linchudeng/Reca-Audio/UniAudio/data/base_v1/`。同目录 `data_audit.json` 记录每套清单的 SHA256、缺失 ID 和训练集交集。已完成 smoke 读取的预检清单保存在 `data/base_v1_preflight/`。

| 集合 | 实际记录 |
|---|---:|
| AudioCaps 官方 test | 4,875 个官方 caption ID 中 4,411 条有本地音频，按来源片段与内容去重后选 883 条 |
| MusicCaps | 1,004 个可用候选，固定抽取 1,000 条 |
| MMAU-test-mini | 1,000 题 |
| 开发集 | 200 条，AudioCaps validation 100、MusicCaps 60、MMSU 40 |
| Codec AudioCaps validation | 200 条 |
| Codec MusicCaps | 200 条 |
| Codec VCTK | 固定抽取 200 条带文本的 mic2 音频，官方 ZIP 成员 CRC 全部验证通过。已完成的 20 条 smoke 保留较早冻结的预检清单 |
| Smoke | 六套，各 20 条 |

开发集对正式清单使用文件 SHA256、来源组和可用 YouTube ID 检查，交集均为零。对历史 ReCA `train_7070` 的文件 SHA 和可用 YouTube ID 也未命中。MMAU 和 MMSU 的原始录音来源字段不完整，UniAudio 的原预训练成员关系无法核实。AudioCaps validation 音频由固定的 OpenSound revision 提取，并与官方 CSV 的 ID、YouTube ID 和截取位置交叉验证。MusicCaps 开发音频来自固定 CLAPv2 revision 的首个分片，筛去正式来源。 [AudioCaps 音频分发](https://huggingface.co/datasets/OpenSound/AudioCaps/tree/b29b3243d6ce49c2cd0d48d4b5f0701ae7969ded) · [MusicCaps 开发来源](https://huggingface.co/datasets/CLAPv2/MusicCaps/tree/02cc1186f497984e7f0c4e74dbc536c862904655)

服务器 V100-SXM2-32GB 的 CUDA 能力为 `sm_70`，驱动 580.173.02。PyTorch `2.6.0+cu124` 的 math SDPA 算子检查中，FP16 对 FP32 的最大绝对误差为 0.001513。全量 smoke 在独立的 Python 3.11 环境通过。Codec 导入旧 Fairseq 时临时沿用 Python 3.10 的 dataclass 默认值规则，结束导入后恢复。AR 仅跳过不会实例化的 Codec 导入。Python 3.10 的 Fairseq 导入也已通过，当前这份端到端结果使用 Python 3.11。

已按确认清理早期 `reca_matrix_v1` 的三个终点、b6 的三个中间权重和 pip 下载缓存。删除前记录路径、尺寸和 SHA256 到服务器 `UniAudio/logs/disk_cleanup_*_20261203.*`，b6 的 2000 步终点仍在。清理结束时用户目录读数约 338 GiB，系统盘剩约 173 GiB。后续数值随新下载和独立环境变化。

## 端到端 Smoke

服务器 `/home/linchudeng/Reca-Audio/UniAudio/smoke/base_smoke20_v1/` 保存 WAV、逐样本结果、参数、运行日志与 `verified_summary.json`。16 个阶段各覆盖 20 条，最终验证中失败数为零，24 kHz 输出文件逐个通过 SHA256 核验。原始 QA 阶段因调用方重复转置 audio token 而失败，日志完整保留。用修正后的入口、原来的固定 Prompt、种子和离线 token 重跑，结果在 `smoke/base_smoke20_qa_fixed/`。

| 任务 | 成功数 | 峰值显存分配 | 阶段中位耗时 | 输出中位时长 |
|---|---:|---:|---:|---:|
| T2A | 20/20 | AR 19.29 GiB，解码 9.15 GiB | AR 36.80 秒，解码 4.38 秒 | 24.60 秒 |
| T2M | 20/20 | AR 19.29 GiB，解码 9.15 GiB | AR 34.01 秒，解码 1.96 秒 | 22.80 秒 |
| Audio Caption | 20/20 | 19.29 GiB | 1.06 秒 | — |
| Music Caption | 20/20 | 19.29 GiB | 5.52 秒 | — |
| MMAU QA | 20/20 | 19.29 GiB | 0.56 秒 | — |
| Codec VCTK | 20/20 | 解码 9.15 GiB | 解码 1.14 秒 | 3.52 秒 |
| Codec AudioCaps validation | 20/20 | 解码 9.15 GiB | 解码 2.24 秒 | 10.08 秒 |
| Codec MusicCaps | 20/20 | 解码 9.15 GiB | 解码 1.15 秒 | 10.08 秒 |

编码阶段峰值为 8.79–11.17 GiB。耗时按单样本计算，剔除模型加载。AR 模型实际为 4,864,148,480 个参数。使用 `llm_ep3.checkpoint` 做工程验收，SHA256 为 `2f71136c7410e3958bc32abe7f82854f36f874a06f3fcd7a4a1eb84aa1801330`。Codec SHA256 为 `bbbf67435108466f7f36fd098238372148d5cb8d4e10e615a6ed83da1f1a9f45`。依赖权重的完整 SHA256 见服务器 `weights/29690cd_ep3/sha256.log`。两项生成入口严格只读取 `id` 和 `caption`。样本 `105450` 在单条预验和 20 条 smoke 两次运行的 seed、前缀哈希及两路输出 token 哈希逐项相同。评分阶段再读取参考音频。

## 指标验收

| 指标 | Smoke 数值 | 说明 |
|---|---:|---|
| T2A CLAP | 0.1251 | LAION CLAP 非融合权重，20 条，长音频按样本 ID 固定裁剪种子 |
| T2A FD | 110.9804 | CNN14，20 对音频，本地补充口径 |
| T2A KL | 3.0243 | Stability PaSST，20 对音频 |
| T2M CLAP | 0.3220 | 与 T2A 同一评分口径，20 条 |
| T2M FAD | 4.6894 | TorchVGGish 浮点嵌入，无 PCA，20 对音频，参考 200 个、生成 389 个特征帧 |
| T2M KL | 1.9628 | Stability PaSST，20 对音频，本地补充口径 |
| Audio Caption CIDEr | 0.9465 | COCO PTB 与 `pycocoevalcap 1.2`，20 条单参考 |
| MMAU accuracy | 4/20，20.0% | 固定原 Prompt，保存全部原始输出 |
| VCTK STOI | 0.8748 | `pystoi 0.4.1`，20 对，单声道 10 kHz 起点对齐，按较短一侧裁尾 |

上述分数用于验收覆盖和计算链路，来自最初的可变时长 smoke。T2A/T2M 后续统一采用 10 秒生成目标和逐对等长评分。新口径详见 [评测协议](base_protocol.md)。

### 10 秒协议复验

服务器 `/home/linchudeng/Reca-Audio/UniAudio/smoke/base_duration10_v1/` 保存两条实测 WAV、推理日志和逐样本评分 JSON。两条都生成 125 帧 Reconstruction Tokens，均解码为 24 kHz、240,000 样本。两对均通过 CLAP 评分，补静音量均为零。

| 任务 | 样本 ID | 原始参考时长 | 生成 WAV | 配对评分长度 |
|---|---|---:|---:|---:|
| T2A | `105391` | 9.84775 秒 | 10 秒 | 236,346 样本，9.84775 秒 |
| T2M | `13n6n6nKMhI_130` | 10.0163125 秒 | 10 秒 | 240,000 样本，10 秒 |

首次评分遇到 LAION CLAP 单条文本输入丢失批次维度。评分入口在单条批次中临时复制 Caption 以维持批次维度，随后仅保留原样本的嵌入。沿用两条已生成音频重跑通过。

- PaSST 按 Stability Audio 的固定实现用 32 kHz 波形计算 KL(generated || reference)。使用上游逐条概率提取，评分入口要求预测与参考完整配对。PaSST 权重 SHA256 为 `302903fa8c4aee817b11dc982da0b29aaf8d11a3e722420476d0a12c9db70c2c`。CLAP 使用本地非融合权重，超过模型窗口的随机裁剪按样本 ID 固定种子。CNN14 FD 和 TorchVGGish FAD 用于本地补充评分，协议名称保留各自的后端。 [Stable Audio Metrics](https://github.com/Stability-AI/stable-audio-metrics/tree/fd55536cc812c460ecc421220864993c7f168184) · [AudioCraft 指标](https://facebookresearch.github.io/audiocraft/docs/METRICS.html)
- OpenL3 FD、MusicGen 原版 FAD/KL、GPT Relevance/Fluency，以及 STOI 以外的 Codec Table 1 指标仍待验收。评测协议与 Base 选择规则见 [base_protocol.md](base_protocol.md)。`ep2` 还没有参与开发集比较。
