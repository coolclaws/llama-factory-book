## 附录C 术语表

本术语表收录了 LLaMA-Factory 源码及大语言模型微调领域中的常用术语，按英文字母顺序排列。每个条目包含英文全称、中文译名及简要解释。

### A

**Adapter（适配器）**：在预训练模型中插入的小型可训练模块，用于在不修改原始权重的前提下实现任务适配。LoRA、Prefix Tuning 等均属于适配器方法。

**Attention（注意力机制）**：Transformer 架构的核心组件，通过计算查询（Query）、键（Key）、值（Value）之间的相关性来动态聚合信息。自注意力（Self-Attention）使每个位置都能关注序列中的其他位置。

**AWQ** — Activation-aware Weight Quantization（激活感知权重量化）：一种仅对权重进行量化的方法，通过分析激活值的分布来确定量化参数，在保持模型精度的同时实现高效压缩。

### D

**DeepSpeed ZeRO** — Zero Redundancy Optimizer（零冗余优化器）：微软开发的分布式训练优化技术，通过将优化器状态、梯度和模型参数分片到不同设备上，大幅减少每张 GPU 的显存占用。分为 Stage 1/2/3 三个级别，优化程度依次递增。

**DoRA** — Weight-Decomposed Low-Rank Adaptation（权重分解低秩适应）：LoRA 的改进版本，将预训练权重分解为幅度（magnitude）和方向（direction）两个分量，仅对方向分量应用低秩更新，使微调行为更接近全参数微调。

**DPO** — Direct Preference Optimization（直接偏好优化）：一种无需训练奖励模型的对齐方法，直接利用人类偏好数据优化策略模型。通过数学推导将 RLHF 的目标函数转化为一个简单的分类损失。

### E

**Embedding（嵌入）**：将离散的 Token 映射为连续向量表示的过程或结果。嵌入层是 Transformer 模型的第一层，负责将输入的 Token ID 转换为密集向量。

### F

**Flash Attention（闪存注意力）**：一种 IO 感知的精确注意力计算算法，通过分块计算和减少 GPU 高带宽内存（HBM）访问次数来加速注意力计算，同时降低显存占用，且不牺牲计算精度。

**FSDP** — Fully Sharded Data Parallel（完全分片数据并行）：PyTorch 原生的分布式训练策略，类似于 DeepSpeed ZeRO Stage 3，将模型参数、梯度和优化器状态完全分片到各个 GPU 上。

### G

**GAE** — Generalized Advantage Estimation（广义优势估计）：PPO 算法中用于估计优势函数的方法，通过引入衰减因子在偏差和方差之间取得平衡，使策略梯度的估计更加稳定。

**GaLore** — Gradient Low-Rank Projection（梯度低秩投影）：一种显存高效的全参数训练方法，通过将梯度投影到低秩子空间来减少优化器状态的显存占用，在保持全参数训练效果的同时降低显存需求。

**GGUF** — GPT-Generated Unified Format：llama.cpp 项目使用的模型文件格式，支持多种量化方式，专为 CPU 和边缘设备推理设计。LLaMA-Factory 支持将微调后的模型导出为 GGUF 格式。

**GPTQ** — GPT Quantization（GPT 量化）：一种训练后量化方法，基于近似二阶信息（Hessian 矩阵）逐层对权重进行量化，能够在 4-bit 甚至 3-bit 精度下保持较好的模型性能。

**Gradient Checkpointing（梯度检查点）**：一种以计算换显存的技术，在前向传播时不保存中间激活值，而是在反向传播时重新计算。可显著降低显存占用，代价是约增加百分之三十的计算时间。

### K

**KL Divergence** — Kullback-Leibler Divergence（KL 散度）：衡量两个概率分布差异的非对称度量。在 RLHF 中用于约束策略模型与参考模型的输出分布不会偏离过远，防止奖励模型被过度利用。

**KTO** — Kahneman-Tversky Optimization：基于行为经济学中前景理论的对齐方法，不需要成对的偏好数据，仅需标注每个回复的好坏即可训练。相比 DPO 降低了数据标注成本。

### L

**LoRA** — Low-Rank Adaptation（低秩适应）：一种参数高效微调方法，通过在预训练权重旁并联低秩矩阵对（A 和 B）来近似全参数更新。微调时仅训练低秩矩阵，大幅减少可训练参数量和显存占用。

### M

**Mixed Precision（混合精度训练）**：同时使用 FP16（或 BF16）和 FP32 数据类型进行训练的技术。前向和反向传播使用低精度以加速计算，权重更新和损失缩放使用高精度以保持数值稳定。

### N

**NF4** — NormalFloat 4-bit（四比特正态浮点）：QLoRA 提出的一种 4-bit 量化数据类型，假设权重服从正态分布，针对此分布设计了最优的量化分位点，比标准 INT4 量化能更好地保留模型信息。

### O

**ORPO** — Odds Ratio Preference Optimization（赔率比偏好优化）：将 SFT 和偏好对齐融合到单一训练阶段的方法，通过在语言模型损失中加入赔率比项来惩罚不期望的回复，简化了对齐训练流程。

### P

**PagedAttention（分页注意力）**：vLLM 推理引擎的核心技术，借鉴操作系统虚拟内存的分页管理思想，将 KV Cache 组织为固定大小的物理块，消除了显存碎片并支持灵活的显存共享。

**PEFT** — Parameter-Efficient Fine-Tuning（参数高效微调）：一类仅训练少量参数即可实现模型适配的方法的统称，同时也是 HuggingFace 提供的同名开源库。包括 LoRA、Prefix Tuning、Prompt Tuning 等技术。

**Pipeline Parallel（流水线并行）**：将模型的不同层分配到不同 GPU 上的并行策略。数据以微批次的形式在各 GPU 间流水线式传递，适用于模型层数多但单层参数量不大的场景。

**PPO** — Proximal Policy Optimization（近端策略优化）：一种强化学习算法，通过限制策略更新幅度（Clipping）来保证训练稳定性。在 RLHF 中用于基于奖励模型的反馈来优化语言模型的生成策略。

### Q

**QLoRA** — Quantized Low-Rank Adaptation（量化低秩适应）：在 LoRA 基础上引入 NF4 量化的方法，将基座模型量化为 4-bit 后再注入 LoRA 适配器进行训练。使得在单张消费级 GPU 上微调数十亿参数的模型成为可能。

### R

**RLHF** — Reinforcement Learning from Human Feedback（基于人类反馈的强化学习）：通过人类偏好数据训练奖励模型，再利用强化学习算法（如 PPO）优化语言模型使其输出与人类期望对齐的技术路线。

**RoPE** — Rotary Position Embedding（旋转位置编码）：一种相对位置编码方法，通过对查询和键向量施加旋转变换来编码位置信息。具有良好的长度外推性质，被 LLaMA、Qwen 等主流模型广泛采用。

### S

**SFT** — Supervised Fine-Tuning（监督微调）：使用标注的指令-回复数据对预训练模型进行微调的过程。这是大语言模型对齐流程中的第一步，使模型学会遵循人类指令。

**SimPO** — Simple Preference Optimization（简单偏好优化）：DPO 的简化变体，使用序列平均对数概率作为隐式奖励，无需参考模型即可进行偏好优化，进一步降低了训练的计算开销。

### T

**Tensor Parallel（张量并行）**：将模型单层中的权重矩阵沿特定维度切分到多张 GPU 上的并行策略，每张 GPU 仅计算部分结果后通过通信汇聚。适用于单层参数量过大无法放入单卡的场景。

**Tokenizer（分词器）**：将原始文本切分为 Token 序列的组件。现代大语言模型多采用 BPE（字节对编码）或 SentencePiece 等子词分词算法，能够在词汇量和表达能力之间取得平衡。

**Transformer**：由 Vaswani 等人于二零一七年提出的基于自注意力的神经网络架构，由编码器和解码器两部分组成。当前主流大语言模型均采用仅解码器（Decoder-only）的 Transformer 变体。

### V

**Value Head（价值头）**：在 PPO 训练中附加到语言模型之上的线性层，用于预测每个 Token 位置的状态价值。价值函数的估计用于计算优势函数，是策略梯度算法的关键组成部分。
