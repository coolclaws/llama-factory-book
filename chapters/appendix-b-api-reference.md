## 附录B API 参考

本附录汇总 LLaMA-Factory 中核心参数类与关键函数的接口说明，为读者在实际使用和二次开发时提供快速查阅索引。

### ModelArguments 参数

`ModelArguments` 定义了模型加载相关的所有参数，位于 `src/llamafactory/hparams/model_args.py`。以下为核心参数列表：

| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `model_name_or_path` | str | — | 模型路径或 HuggingFace 模型标识符 |
| `cache_dir` | str | None | 模型缓存目录 |
| `model_revision` | str | "main" | 模型版本 |
| `quantization_bit` | int | None | 量化位数（4 或 8） |
| `quantization_method` | str | "bitsandbytes" | 量化方法（bitsandbytes/gptq/awq） |
| `double_quantization` | bool | True | 是否启用双重量化 |
| `quantization_type` | str | "nf4" | 量化数据类型 |
| `rope_scaling` | str | None | RoPE 缩放策略（linear/dynamic） |
| `flash_attn` | str | "auto" | Flash Attention 模式 |
| `use_unsloth` | bool | False | 是否使用 Unsloth 加速 |
| `visual_inputs` | bool | False | 是否处理视觉输入 |
| `compute_dtype` | str | None | 计算数据类型（fp16/bf16/fp32） |

### DataArguments 参数

`DataArguments` 定义了数据处理相关参数，位于 `src/llamafactory/hparams/data_args.py`：

| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `dataset` | str | None | 数据集名称，多个以逗号分隔 |
| `dataset_dir` | str | "data" | 数据集目录路径 |
| `template` | str | None | 对话模板名称 |
| `cutoff_len` | int | 1024 | 序列最大截断长度 |
| `max_samples` | int | None | 每个数据集的最大样本数 |
| `overwrite_cache` | bool | False | 是否覆盖数据缓存 |
| `preprocessing_num_workers` | int | None | 数据预处理并行数 |
| `streaming` | bool | False | 是否使用流式数据加载 |
| `split` | str | "train" | 数据集划分 |
| `mix_strategy` | str | "concat" | 多数据集混合策略 |
| `interleave_probs` | str | None | 交错采样概率 |
| `packing` | bool | False | 是否启用序列打包 |

### TrainingArguments 扩展参数

LLaMA-Factory 在 HuggingFace `TrainingArguments` 基础上进行了扩展。除标准参数（如 `learning_rate`、`num_train_epochs`、`per_device_train_batch_size`）外，常用的扩展参数包括：

- `plot_loss`（bool）：训练结束后是否绘制损失曲线。
- `upcast_layernorm`（bool）：是否将 LayerNorm 权重上转为 FP32 以提升稳定性。

标准训练参数的完整说明请参阅 HuggingFace Transformers 官方文档。

### FinetuningArguments 参数

`FinetuningArguments` 定义了微调策略相关参数，按微调方式分为三类：

**Freeze 冻结微调**：
- `freeze_trainable_layers`（int）：可训练的层数，正数表示最后 N 层，负数表示最前 N 层。
- `freeze_trainable_modules`（str）：可训练的模块名称匹配模式。
- `freeze_extra_modules`（str）：额外冻结的模块名称。

**LoRA 微调**：
- `lora_rank`（int，默认 8）：LoRA 的秩。
- `lora_alpha`（float，默认 16）：LoRA 的缩放系数。
- `lora_dropout`（float，默认 0）：LoRA 的 Dropout 比率。
- `lora_target`（str）：LoRA 目标模块，多个以逗号分隔。
- `use_dora`（bool）：是否使用 DoRA（权重分解低秩适应）。
- `use_rslora`（bool）：是否使用 Rank-Stabilized LoRA。
- `create_new_adapter`（bool）：是否创建新适配器而非加载已有的。
- `additional_target`（str）：额外设为可训练的模块。

**Full 全参数微调**：全参数微调无额外专属参数，使用标准 TrainingArguments 控制训练行为。

### GeneratingArguments 参数

`GeneratingArguments` 定义了推理生成相关参数：

| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `do_sample` | bool | True | 是否启用采样 |
| `temperature` | float | 0.95 | 采样温度 |
| `top_p` | float | 0.7 | 核采样阈值 |
| `top_k` | int | 50 | Top-K 采样 |
| `max_new_tokens` | int | 512 | 最大生成长度 |
| `repetition_penalty` | float | 1.0 | 重复惩罚系数 |
| `length_penalty` | float | 1.0 | 长度惩罚系数 |

### 关键函数签名

以下列出最常用的核心函数及其签名说明：

```python
def load_model_and_tokenizer(
    model_args: ModelArguments,
    finetuning_args: FinetuningArguments,
    is_trainable: bool = False,
    add_valuehead: bool = False,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """加载模型和分词器，根据参数决定是否注入适配器和量化。"""
```

```python
def run_sft(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: Seq2SeqTrainingArguments,
    finetuning_args: FinetuningArguments,
    generating_args: GeneratingArguments,
    callbacks: list[TrainerCallback] = [],
) -> None:
    """执行监督微调（SFT）的完整训练流程。"""
```

```python
def run_dpo(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: Seq2SeqTrainingArguments,
    finetuning_args: FinetuningArguments,
    callbacks: list[TrainerCallback] = [],
) -> None:
    """执行直接偏好优化（DPO）训练流程。"""
```

```python
def run_ppo(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: Seq2SeqTrainingArguments,
    finetuning_args: FinetuningArguments,
    generating_args: GeneratingArguments,
    callbacks: list[TrainerCallback] = [],
) -> None:
    """执行近端策略优化（PPO）训练流程。"""
```

```python
def export_model(
    model_args: ModelArguments,
    finetuning_args: FinetuningArguments,
) -> None:
    """导出合并后的模型，支持 HuggingFace 和 GGUF 格式。"""
```

### YAML 配置模板示例

以下为 LoRA SFT 训练的典型配置模板：

```yaml
### 模型参数
model_name_or_path: Qwen/Qwen2-7B-Chat
quantization_bit: 4
quantization_method: bitsandbytes

### 数据参数
dataset: alpaca_zh
template: qwen
cutoff_len: 2048
max_samples: 5000

### 微调参数
stage: sft
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: all

### 训练参数
output_dir: saves/qwen2-7b/lora/sft
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 5.0e-5
num_train_epochs: 3.0
fp16: true
plot_loss: true
```

### 环境变量说明

LLaMA-Factory 支持通过环境变量控制运行行为：

- `CUDA_VISIBLE_DEVICES`：指定可用的 GPU 设备编号。
- `LLAMAFACTORY_VERBOSITY`：设置日志级别（如 `INFO`、`DEBUG`）。
- `USE_MODELSCOPE_HUB`：设为 `1` 时从 ModelScope 下载模型。
- `FORCE_TORCHRUN`：设为 `1` 时强制使用 `torchrun` 启动分布式训练。
- `GRADIO_SERVER_PORT`：指定 WebUI 服务端口号。
- `GRADIO_SHARE`：设为 `1` 时创建 Gradio 公共链接。
