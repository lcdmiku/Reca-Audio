# UniAudio 2.0 复现与后训练可行性审查

审查日期 2026-12-03。论文版本 `2602.04683v3`。官方源码 `dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c`。权重仓库 revision `29690cd7c4ca26050b8199a17a831f66a9376f54`。本阶段完成论文、源码、发布文件和评测协议审查。GPU 实测、权重 SHA256 和 checkpoint 实际张量计数待 smoke。 [论文](https://arxiv.org/html/2602.04683v3) · [源码版本](https://github.com/yangdongchao/UniAudio2/tree/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c) · [权重版本](https://huggingface.co/Dongchao/UniAudio2_ckpt/tree/29690cd7c4ca26050b8199a17a831f66a9376f54)

## 判断

**值得用一张 V100 做独立 smoke。** UniAudio 2.0 公开了音频和音乐的推理脚本及部分自动评分入口。它适合研究「音频 reasoning 信息能否改善纯文本条件下的生成」。公开版仍缺少论文表格对应的完整测试清单、唯一 checkpoint 映射和部分评分细节。第一个可验收目标是建立可复用的本地 Base，并逐项标注论文协议一致性。

**首轮资产约 53.0 GB。** 原生 AR 模型按发布结构静态估计约 4.864B 参数，另有 ReasoningCodec、SQCodec 和冻结声学模型。可分进程做音频编码、AR 推理、波形解码。单卡峰值和吞吐要实测。通用声音编辑也应单独验证。当前公开 CLI 有声音/音乐理解和生成任务，仓库另有语音编辑脚本，未核实等价于 Audio-Omni 的开放域 Add/Remove/Extract 接口。 [原生 CLI](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/multi_task_inference.py) · [评测目录](https://github.com/yangdongchao/UniAudio2/tree/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/evaluation)

## 1. 架构与实际数据流

| 路径 | 执行入口与张量 |
|---|---|
| 音频编码 | `ReasoningTokenizer.tokenize` 读取波形、立体声转单声道并重采样至 24 kHz。Whisper 和 WavLM 支路用 16 kHz，音乐 SSL 见 codec 配置。`fetch_codes_batch` 产出 reasoning 与 reconstruction 两个流，保存为 `*_reason.pt` 和 `*_semantic.pt`，各为 `[8,T]`。截止到有效长度，代码分别按约 5 Hz 和 12.5 Hz 估算帧数。短音频默认走重复补齐后截 token 的路径，须记录真实样本数和 token 数。 |
| Audio Caption / Audio QA / Music Caption | `_encode_audio_to_tokens` → `run_understanding` → `evaluation/audio_music_caption_task.py` 或 `evaluation/audio_understanding.py`。两个离散音频流被分段打包。Audio QA 另接收问题文本。每个时步的 8 个音频 codebook embedding 按 mask 求和，经理解专家进入共享主干。文本位置使用词嵌入进入同一主干，text head 产出回答或 caption。 |
| TTA / TTM | `run_generation_stage1` → `evaluation/audiogen_task.py` 或 `evaluation/musicgen_task.py`。任务 prompt 和 caption 构成前缀。`Model_stage3.generate_frame` 的全局模型跨时步递推，生成专家和局部解码器在帧内自回归生成 8 个 codebook ID。先生成 reasoning 段，再生成 reconstruction 段，后者通过 offset 从共享音频词表取回。 |
| 波形生成 | `run_generation_stage2` → `ReasoningTokenizer.detokenize_no_reason` → `AudioDiffusion1D.inference_codes` → `SQCodec.decode`。公开 `TTA/TTM` 路径保存两种 token，波形解码只读取生成的 reconstruction tokens。Codec flow 从噪声产生 latent，再由 SQCodec 输出 24 kHz 音频。 |
| Codec 重建 | 用 `ReasoningTokenizer.tokenize` 对真实音频编码，再用 `detokenize_no_reason` 解码。另有 `detokenize` 可显式同时给两路 token。两条解码路线需要各自记录，前者直接对应公开生成的波形后端。Codec 重建测试衡量编码与解码的保真度。 |

[ReasoningTokenizer](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/tools/tokenizer/ReasoningCodec_film/reason_tokenizer.py) · [AR 模型](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_models/model_new.py) · [论文 §3–4](https://arxiv.org/html/2602.04683v3#S3)

### 参数与内存

以下是用 `Model_stage3`、发布的 `llm_config.yaml` 和仓库 GPT 实现逐矩阵计算的静态估计。独立统计源码创建的文本 embedding 与 LM head，包含 RMSNorm，不计 KV/旋转位置缓存及 codec。正式记录以实载模型 `named_parameters()` 去重分组和 `state_dict` dtype 计数为准。

| 组件 | 参数约数 |
|---|---:|
| 28 层共享主干，含词嵌入与 LM head | 3.607B |
| 3 层理解专家 | 302.0M |
| 2 层生成专家 | 201.3M |
| 4 层音频局部解码器 | 243.3M |
| 音频 embedding | 302.7M |
| 8 个 codebook 的音频输出 head | 201.8M |
| 局部解码投影 | 6.3M |
| AR 模型合计 | 4.864B |
| 候选生成侧更新范围（生成专家、局部解码器、音频 head 和投影） | 652.7M |

AR 参数本体约 **9.06 GiB FP16** 或 **18.12 GiB FP32**。原生 `model.to(device=device)` 不指定精度，需记录实际模型 dtype。KV cache 默认全局 2,048 位置，局部 8 位置，另外有解码瞬时分配。29.19 GB LLM 文件是发布快照的磁盘大小，不能用于推断 GPU 占用。官方 codec 加载器还创建 Whisper encoder、WavLM、Music SSL、Flow 和 SQCodec，不能从归档大小可靠拆分。需要分别报告已加载、冻结、参与计算的参数和 CPU/GPU 峰值。 [模型配置](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_models/config.py) · [GPT 实现](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_models/lit_model.py) · [发布 YAML](https://huggingface.co/Dongchao/UniAudio2_ckpt/blob/29690cd7c4ca26050b8199a17a831f66a9376f54/llm_config.yaml)

## 2. V100 环境方案与阻塞

1. 独立 Linux 环境，以 Python 3.10 为起点。先核实 NVIDIA driver、GPU `sm_70`、每卡显存、CPU RAM 和用户目录余量。官方 `pyproject.toml` 固定 `torch/torchaudio=2.4.1` 与 `transformers=4.57.0`。后者的 `from_pretrained` 在读取 PyTorch `.bin` 权重时要求 PyTorch ≥2.6，而所发布 WavLM 权重只有 `.bin`。优先验证同版本 PyTorch/torchaudio 2.6.x CUDA wheel（候选 cu124，需核实驱动和 wheel 的 `sm_70`），保留原 Transformers 版本。Whisper medium 选 safetensors。保留依赖清单与 `pip check`，检查 `fairseq`、OmegaConf、`openai-whisper` 和 PEFT 能否导入。 [上游依赖](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/pyproject.toml) · [Transformers 加载条件](https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/utils/import_utils.py#L1532)
2. V100 没有原生 BF16 Tensor Core，也不支持上游 FlashAttention 2 的 CUDA 路径。AR 注意力走 PyTorch SDPA。先用 math SDPA 作可验证参考，只有在同输入、同 mask 下通过对照才用可运行的高效后端。保留因果 mask、KV 位置、量化距离及采样顺序。 [V100 架构](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf#page=43) · [FlashAttention 支持范围](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support) · [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
3. 源码硬编码 BF16 autocast 的位置包括 `reason_tokenizer.py` 编码和解码、`decode_wav.py`，还要检查 `AudioDiffusion1D` 的 autocast 边界与 Torch/Transformers 子模块。先建立数秒样本的 FP32 参考，V100 上再用 FP16 autocast。出现非有限值、RVQ token 异常改变或解码异常时，对相应算子局部保留 FP32。检查 codebook agreement、每流长度、音频时长和有限值，记录 dtype 差异。 [Tokenizer 源码](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/tools/tokenizer/ReasoningCodec_film/reason_tokenizer.py) · [批解码入口](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/tools/tokenizer/ReasoningCodec_film/decode_wav.py)
4. 用实际文件 `tools/tokenizer/ReasoningCodec_film/infer_config.yaml`。修正其中相对权重路径，`--resume` 和 `--codec_ckpt` 分别指向 LLM 与 codec。`test.sh` 部分示例将 `--audio_model_path` 传为 LLM 权重。当前环境/路径修正无需修改权重。PyTorch 2.6 变更了 `torch.load` 默认行为，若旧归档被拒绝，先核查发布出处、摘要和结构；必要时用隔离的 CPU 权重提取步骤处理可信发布件。LLM loader 严格加载，codec 原生 `strict=False` 要记录 missing/unexpected keys，并验证核心模块确实有加载，尤其是量化与 flow。 [官方示例](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/test.sh) · [In­fer YAML](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/tools/tokenizer/ReasoningCodec_film/infer_config.yaml) · [LLM loader](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_utils/train_utils.py#L159)

### 权重下载清单

| 文件路径 | 十进制大小 | 阶段 |
|---|---:|---|
| `llm_ep3.checkpoint` + `llm_config.yaml` | 29.19 GB + 1.1 KB | 官方 `test.sh` 默认，作为首个候选 Base |
| `ReasoningCodec.checkpoint` | 15.15 GB | LLM 对应 codec，reasoning 4096、reconstruction 8192 codebook |
| `music_ssl.pt` | 3.96 GB | codec 音乐 SSL |
| `sqcodec.pth` | 1.23 GB | codec 波形重建 |
| `whisper-medium/{model.safetensors,config.json,preprocessor_config.json}` | 3.06 GB 加小文件 | Whisper encoder 和特征提取 |
| `wavlm/{pytorch_model.bin,config.json}` | 0.38 GB 加小文件 | WavLM encoder |
| `model_config.json`, `sqcodec_config.yaml`, `prompt.json` | 小文件 | codec 配置与内部 prompt |

权重和配置限定同一 HF revision。源码自带 `tools/tokenizer/Text2ID/llama3_2_tokenizer`，`Model_stage3` 构造后从整模型 checkpoint 恢复。首轮跳过额外 Llama 权重、`llm_ep1/ep2`、粤语和编辑权重、重复的 Whisper 格式。`ReasonCodec_1024.checkpoint`（19.02 GB）仅在确认其对应论文 tokenizer 对照时单独取用。评测特征模型等到评分口径锁定后按需获取。先预留首轮资产约 53 GB 与下载临时空间，预检用户目录总量符合现有 400 GB 约束。 [权重文件树](https://huggingface.co/Dongchao/UniAudio2_ckpt/tree/29690cd7c4ca26050b8199a17a831f66a9376f54) · [上游 Quick Start](https://github.com/yangdongchao/UniAudio2/tree/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c#quick-start)

## 3. 官方评测可复现性

所有实测栏目前待运行。公开脚本有推理和部分 scoring。未在源码树找到与论文表格对应的冻结 AudioCaps/MusicCaps 清单、预编码参考 token 清单或完整评测命令。README 推荐 `ep2`/`ep3`，没有对 Table 5、23、24 的逐行 checkpoint 映射。`ep3` 只作为可复跑的公开 Base 候选。

| Benchmark | Task | Metric | 论文结果 | 实测结果 | 差异 | 协议一致性 |
|---|---|---|---|---|---|---|
| AudioCaps | Audio Caption | CIDEr / Relevance / Fluency | 0.69 / 5.51 / 8.31（Table 23） | 待测 | — | 有 caption 推理。需确认参考 caption 列表、CIDEr 实现、GPT judge 版本和聚合。 |
| MusicCaps | Music Caption | Relevance / Fluency | 5.14 / 8.00（Table 23） | 待测 | — | 论文指 MusicCaps test set。需确认实际 ID、评委版本与 prompt。 |
| AudioCaps | Text-to-Audio | KL / FD / CLAP | 3.26 / 50.69 / 0.17（Table 24） | 待测 | — | 论文称遵循 Stable Audio Open。仓库便捷 scorer 默认 CNN14/16 kHz，而 Stable Audio Open 用 PaSST KL、OpenL3 FD。需确认作者评分后端和测试清单。 |
| MusicCaps 协议候选 | Text-to-Music | KL / FAD / CLAP | 1.80 / 3.44 / 未给出对应数值（Table 5） | 待测 | — | 论文称遵循 MusicGen。需确认 MusicCaps 实际子集和 FAD/KL 后端。CLAP 可以作为本地指标。 |
| 本地环境声 QA | Audio QA | 听音问答核验 | 无同任务论文分数 | 待测 | — | `audio_understanding` 可跑。论文另有 InstructS2S-Eval 的 speech S2T/S2S，任务和输入不同。 |
| AudioCaps validation / MusicCaps | Codec 重建 | ViSQOL / AudioBox | Sound 3.10、4.12/5.06/3.58/5.96。Music 4.03、7.51/7.68/6.12/7.87（Table 1） | 待测 | — | 需要确认精确样本、codec 版本、解码模式和评分模型。Table 4 的 MUSHRA 明确标注 1024 codebook。 |

[论文 Table 1、5、23、24 及附录 B.4](https://arxiv.org/html/2602.04683v3) · [官方 caption 脚本](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/evaluation/audio_music_caption_task.py) · [官方 FAD/KL 包装](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/metrics/audiogen_tools/fad_kl.py) · [官方 CLAP 包装](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/metrics/audiogen_tools/clap_score.py)

- **测试 split。** Stable Audio Open 描述了 AudioCaps 的 979 条原始音频、可获取子集和 4,875 条生成提示的协议。MusicGen 将约 5.5K 的 MusicCaps 非均衡集合用于客观结果，将 1K 均衡子集用于定性抽样。引用这两篇论文无法确认 UniAudio 实际保留了哪些样本。先向上游核对失效源文件、参考音频/caption 配对、样本数及使用的一条或多条 caption。 [Stable Audio Open §4.1](https://arxiv.org/html/2407.14358) · [MusicGen §3.2](https://arxiv.org/html/2306.05284)
- **纯文本无参考泄漏。** 公开 `audiogen_task.py`、`musicgen_task.py` 的独立脚本从参考音频 token 字典枚举 ID，还把 `semantic_token`、`reason_token` 传给 `generate_audio`。函数内部未消费两者，前缀仅使用任务 prompt 和文本。上层 CLI 的 TTA/TTM 也只传文本内容。风险在于样本被参考 token 可用性筛选。验证时保存前缀和生成 token 哈希，固定 seed、caption 和模型，去掉或替换参考 token 后哈希应一致。生成和打分分进程，生成阶段只读 prompt manifest。 [声音生成源码](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/evaluation/audiogen_task.py#L192) · [音乐生成源码](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/evaluation/musicgen_task.py#L193)
- **推理参数。** 当前 CLI 默认 seed 888、温度 0.9、top-k 50，任务专用脚本默认 top-k 200。Caption/Audio QA 经 CLI 用 top-k 1，JSON prompt 列表会随机取模板，锁定实验时用明确 `--prompt_text` 并保留原文和 token ID。TTA/TTM 自回归合计最多 500 帧，依靠 EOS 决定实际时长。两个生成脚本在调用 `generate_frame` 时未传递 `cfg_scale`，所以 CLI 参数本身不能证明启用了 AR CFG。Codec 解码的 CFG 是独立设置。论文 A.3.7 给 codec CFG 1.5，建议声音 25 steps，语音/音乐最少 10 steps。当前 CLI 默认 `codec_steps=50`，理解路径还有一段不保存音频的 10-step decode，`--codec_duration` 也未传进当前 stage 2。记录实际调用值和分支，不把 CLI 参数直接当成论文设置。 [CLI 源码](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/multi_task_inference.py) · [论文 A.3.7](https://arxiv.org/html/2602.04683v3#A1.SS3.SSS7)

## 4. ReCA 后训练适配

`llm_utils/task_definition.py` 注册了 `reason_to_semantic`。序列顺序是 `[reason_seq, semantic_seq]`，`loss_key` 只标 `semantic_seq`。`TTA` 和 `TTM` 按 `[caption_seq, reason_seq, semantic_seq]` 排列，监督两个音频段。`audio_understanding` 顺序为问题、两路音频、答案，监督答案。公开树有任务字典、模型 forward、交叉熵工具、FSDP checkpoint 工具，未找到完整可重复启动的 training entrypoint 或对应 packing/collator 实现。 [任务定义](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_utils/task_definition.py)

- **训练语义。** 输入打包为 `[B,T,9]`（8 音频列和最后 1 文本列）。验证 `tokens_mask` 与 `loss_mask` 的移位：`forward` 用 `[:, :-1]` 的 mask 输入全局模型，取下一步 `[:, 1:]` 的 audio target，局部 decoder 用该目标帧较早的 codebook 做帧内 teacher forcing。它返回文本 logits、逐 codebook 音频 logits、目标和 mask。需要构造真实 EOS/BOS、reason/reconstruction 的词表偏移与有效 mask，检查未监督 prefix、PAD 和 text CE。不启用推理 KV cache 做训练。论文定义按流加权 AR loss，公开 helper 存在，仍需核对 8 流实际权重与归一化。 [模型 forward](https://github.com/yangdongchao/UniAudio2/blob/dea57db2ee7cc5416dc5ef4f8ce08eb923a0a61c/llm_models/model_new.py#L402) · [论文 B.3](https://arxiv.org/html/2602.04683v3#A2.SS3)
- **研究切入点。** 把冻结 codec 的 reasoning tokens 当条件，原波形的 reconstruction tokens 当目标，优化音频 token CE。这是与 ReCA 相关的**离散重建对齐**，不复用 Audio-Omni 的 continuous latent Rectified Flow 训练。推理时，纯文本先生成 reasoning 再生成 reconstruction。真实 reasoning 与模型生成的 reasoning 之间仍有分布差异，也需检查真实 reasoning 保留了多少可直接重建的细节。单看重建分数或 teacher-forced CE 无法判断 TTA 是否改善。
- **冻结及最小框架。** 论文 Stage 2 已采用冻结理解专家与跨模态专家、更新生成专家和局部 decoder 的训练形式。可先冻结 codec、共享主干、理解专家、文本 head 和共享音频 embedding，明确选择生成专家/局部 decoder/投影/audio head，核验梯度只流入选定参数。最小框架仍需可测试的 packer、mask/CE、冻结检查、AMP/优化器和可恢复 checkpoint，以及与纯 TTA 的同初始权重和数据曝光对照。8 张 V100 不能自动为当前单卡入口共享显存。先测单卡小 batch 再决定多卡训练机制。 [论文 Stage 2](https://arxiv.org/html/2602.04683v3#A2.SS3)
- **缓存。** 优先离线缓存两个离散流和 caption token，严格关联源音频 SHA、checkpoint SHA、采样率、裁切、dtype 和 tokenizer 版本。这是官方 CLI 可以加载的格式。若冻结上游，hidden cache 可以后续验证，但必须绑定完整 teacher-forced 前缀、位置、mask、prompt 和打包顺序。改任务序列或在自由生成时更换历史 token 后，原缓存失效。

## 5. 最小 smoke 与正式评测前验收

1. 先走 Linux import、SDPA FP32/FP16 和依赖核验。确认有可用 V100，检查 CPU RAM、磁盘和 `CUDA_VISIBLE_DEVICES`。下载只取清单文件并记录流式 SHA256。单卡、batch=1、分进程运行 codec 编码、AR、codec 解码。运行日志写独立目录。
2. 每类先做一条。用环境声和音乐各一条检查 caption，同一环境声做一个可核查的问题。TTA 和 TTM 各用一个固定文本、seed 与模板，保存两路 token 和 24 kHz 音频。重建使用已知源音频，记录 reconstruction-only 与两路 codec decode 的可用性、原长和输出长。与真实波形、正确 codebook 区间和 EOS 对照。
3. 使用一个低成本重复性样本，验证 AR 纯文本输入、复跑 seed、非空输出、长度和 dtype。分别上报初始化、首个 token、解码和峰值显存，以及组件参数计数、codec load-key 差分。分清首次加载耗时和每样本吞吐，以此估算正式规模。正式前同时验收评分器版本、文本与音频配对、样本覆盖、缺失/失败详细清单。
4. 如果官方协议仍有缺口，先用经过训练重叠审计且冻结的 AudioCaps/MusicCaps 清单建立本地 Base。声音 TTA 优先锁定 OpenL3 FD、PaSST KL 与已记录版本的 CLAP。音乐单独核对 MusicGen FAD/KL 口径，使用对应论文协议已证实的实现，记录本地参数与论文差异。保存逐样本输出和阈值/聚合版本，分组统计同一音频的多条 caption。后续正式评测或后训练以 smoke 报告和方案确认作为入口。
