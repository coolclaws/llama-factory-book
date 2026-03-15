# 第1章 项目概述

## 1.1 项目背景与发展历史

LLaMA-Factory 是由开发者 hiyouga 于 2023 年中期发起的开源项目，最初定位为 LLaMA 系列模型的微调工具。随着大语言模型生态的快速演进，项目逐步扩展为一个支持超过百种模型架构的一站式微调平台。项目在 GitHub 上迅速积累了数万颗星标，成为中文社区中最受欢迎的 LLM 微调框架之一。

从版本演进来看，项目经历了几个关键阶段：早期版本聚焦于 LoRA 微调 LLaMA 模型；中期引入了 RLHF、DPO 等对齐训练方法；后期则全面整合了 Web UI、API 服务、多节点分布式训练等生产级功能。项目的命名也从最初的 LLaMA-Efficient-Tuning 更名为 LLaMA-Factory，体现了其从"工具脚本"向"微调工厂"的定位转变。

## 1.2 核心功能与训练方法

LLaMA-Factory 支持的训练方法覆盖了当前主流的大模型微调范式：

### 1.2.1 监督微调（SFT）

SFT 是最基础的微调方式，通过指令-回复对进行有监督训练。LLaMA-Factory 同时支持全参数微调和参数高效微调（PEFT），后者包括 LoRA、QLoRA、DoRA 等多种 adapter 方案。

### 1.2.2 人类反馈强化学习（RLHF/PPO）

项目实现了完整的 RLHF 流水线：首先训练奖励模型（Reward Model），然后使用 PPO 算法对策略模型进行强化学习优化。核心入口为 `run_ppo` 工作流：

```python
# PPO 训练的典型调用链
def run_ppo(model_args, data_args, training_args, finetuning_args, generating_args):
    # 1. 加载策略模型与参考模型
    # 2. 加载奖励模型
    # 3. 构建 PPOTrainer
    # 4. 执行训练循环：生成 -> 评分 -> 更新
    ...
```

### 1.2.3 直接偏好优化（DPO）及其变体

DPO 绕过了显式奖励模型的训练，直接利用偏好数据优化策略模型。LLaMA-Factory 还支持多种 DPO 变体，包括 KTO（Kahneman-Tversky Optimization，无需配对偏好数据）和 ORPO（Odds Ratio Preference Optimization，将对齐目标融入 SFT 损失函数）。这些方法统一在 `run_dpo` 入口中通过 `FinetuningArguments.pref_loss` 参数切换。

## 1.3 支持的模型列表

项目通过 HuggingFace Transformers 的 `AutoModel` 体系提供广泛的模型支持：

- **LLaMA 系列**：LLaMA、LLaMA-2、LLaMA-3、Code Llama
- **Mistral 系列**：Mistral、Mixtral（MoE 架构）
- **Qwen 系列**：Qwen、Qwen-1.5、Qwen-2
- **ChatGLM 系列**：ChatGLM3、GLM-4
- **Baichuan 系列**：Baichuan、Baichuan-2
- **其他**：Yi、DeepSeek、InternLM、Phi、Gemma、Command-R 等

模型支持的关键在于 `model/loader.py` 中的适配逻辑，以及 `model/patcher.py` 中针对不同架构的补丁机制。每种模型可能有独特的 tokenizer 行为、注意力实现或位置编码方案，这些差异在加载阶段被统一处理。

## 1.4 项目定位：一站式平台 vs 手动脚本

与手动编写训练脚本相比，LLaMA-Factory 的核心价值在于：

1. **配置驱动**：通过 YAML 文件或命令行参数完成全部配置，无需修改代码
2. **Web UI**：基于 Gradio 构建的可视化界面，支持数据预览、参数调整、训练监控
3. **统一接口**：SFT、RLHF、DPO 等不同训练方法共享相同的数据格式和参数体系

安装方式十分简洁：

```python
# 基础安装
pip install llamafactory

# 从源码安装（推荐开发使用）
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

快速上手只需一条命令：

```bash
llamafactory-cli train examples/train_lora/llama3_lora_sft.yaml
```

## 1.5 与其他框架的对比

**Axolotl**：同样基于 HuggingFace 生态，配置驱动，但更侧重于灵活性和社区贡献的 prompt 模板。LLaMA-Factory 在中文社区支持和 Web UI 体验上更具优势。

**OpenRLHF**：专注于 RLHF 训练，使用 Ray 进行分布式调度，在大规模 PPO 训练场景下性能更优。LLaMA-Factory 的 RLHF 实现更轻量，适合中小规模实验。

**TRL（Transformer Reinforcement Learning）**：HuggingFace 官方库，LLaMA-Factory 的 PPO 和 DPO 训练器实际上继承自 TRL，并在其基础上做了大量工程优化和功能扩展。

## 1.6 社区生态

LLaMA-Factory 已形成活跃的社区生态。项目提供了详细的中英文文档、丰富的配置示例（`examples/` 目录），以及基于 ModelScope 的国内镜像支持。社区贡献覆盖了新模型适配、数据集模板、训练技巧分享等方面，并通过 GitHub Issues 和 Discussion 形成了高效的问题反馈机制。
