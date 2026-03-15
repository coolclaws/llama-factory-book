# 第19章 导出与合并

## 19.1 export_model() 函数流程

模型导出是将训练好的 adapter（如 LoRA 权重）与基础模型合并，并保存为可独立部署的完整模型的过程。`export_model()` 函数位于 `src/llamafactory/train/tuner.py` 中，是 `llamafactory-cli export` 命令的核心处理逻辑。

```python
def export_model():
    model_args, data_args, finetuning_args, _ = get_export_args()

    # 加载基础模型和 tokenizer
    model, tokenizer = load_model_and_tokenizer(model_args, finetuning_args)

    # 如果使用了 LoRA，执行 adapter 合并
    if finetuning_args.finetuning_type == "lora" and model_args.adapter_name_or_path:
        model = merge_lora_weights(model)

    # 根据导出配置执行不同的导出路径
    if model_args.export_quantization_bit is not None:
        export_quantized_model(model, tokenizer, model_args)
    else:
        save_merged_model(model, tokenizer, model_args)
```

整个流程遵循"加载-合并-导出"三步范式。加载阶段会根据 `adapter_name_or_path` 自动识别是否需要合并 adapter。关键约束是：合并时不能使用量化后的基础模型，必须加载原始精度的预训练权重。

## 19.2 LoRA Adapter 合并策略

### 19.2.1 merge_and_unload() 详解

LoRA adapter 合并的核心是 PEFT 库提供的 `merge_and_unload()` 方法。该方法将 LoRA 的低秩矩阵乘积加回到原始权重矩阵中，然后移除 LoRA 层的包装：

```python
def merge_lora_weights(model):
    """将 LoRA 权重合并到基础模型中"""
    # merge_and_unload 执行以下操作：
    # W_merged = W_base + scale * (B @ A)
    # 其中 scale = lora_alpha / lora_rank
    model = model.merge_and_unload()
    return model
```

数学上，LoRA 在原始权重矩阵 $W$ 上添加了低秩分解 $\Delta W = BA$，其中 $B \in \mathbb{R}^{d \times r}$，$A \in \mathbb{R}^{r \times k}$，$r$ 为 LoRA 秩。合并操作将 $\Delta W$ 加回 $W$，得到 $W' = W + \frac{\alpha}{r} BA$。

`merge_and_unload()` 内部遍历所有被 LoRA 修改的线性层，执行矩阵加法后替换回标准的 `nn.Linear` 模块。合并后的模型与原始架构完全一致，不再依赖 PEFT 库即可加载和推理。

### 19.2.2 合并后的精度处理

合并过程中的精度管理至关重要。基础模型权重和 LoRA 权重可能使用不同的数据类型：

```python
def merge_lora_weights(model):
    # 确保在合并前将模型转换为全精度
    # 避免半精度运算导致的数值溢出
    for name, param in model.named_parameters():
        if param.dtype == torch.float16:
            param.data = param.data.to(torch.float32)

    model = model.merge_and_unload()

    # 合并后可按需转换回目标精度
    if export_dtype == "float16":
        model = model.half()
    elif export_dtype == "bfloat16":
        model = model.to(torch.bfloat16)

    return model
```

建议在 `float32` 精度下执行合并，避免半精度矩阵运算引入的精度损失，然后在保存前再转换到目标精度。

## 19.3 导出格式支持

### 19.3.1 HuggingFace 标准格式

默认导出格式为 HuggingFace 标准格式，包含模型权重（`model.safetensors` 或分片文件）、配置文件（`config.json`）和 tokenizer 文件：

```python
def save_merged_model(model, tokenizer, model_args):
    output_dir = model_args.export_dir

    # 保存模型权重，支持分片
    model.save_pretrained(
        output_dir,
        max_shard_size=model_args.export_size or "5GB",
        safe_serialization=True,  # 使用 safetensors 格式
    )

    # 同步保存 tokenizer
    tokenizer.save_pretrained(output_dir)

    # 保存配置文件
    model.config.save_pretrained(output_dir)
```

`max_shard_size` 参数控制每个分片文件的最大体积，默认为 5GB。大型模型会被分割为多个 `.safetensors` 文件，并生成 `model.safetensors.index.json` 索引文件记录分片映射。

### 19.3.2 GGUF 格式（llama.cpp）

LLaMA-Factory 本身不直接支持 GGUF 格式导出，但提供了完整的中间格式支持。用户需要先导出 HuggingFace 格式的合并模型，然后使用 `llama.cpp` 的转换工具完成 GGUF 转换：

```python
# 步骤 1：使用 LLaMA-Factory 导出合并模型
# llamafactory-cli export config.yaml

# 步骤 2：使用 llama.cpp 转换为 GGUF
# python llama.cpp/convert_hf_to_gguf.py \
#     --model ./merged_model \
#     --outfile model.gguf \
#     --outtype q4_0
```

### 19.3.3 GPTQ 量化导出

GPTQ（GPT Quantization）量化导出通过 `auto_gptq` 或 `optimum` 库实现。LLaMA-Factory 在导出流程中集成了 GPTQ 量化支持：

```python
def export_quantized_model(model, tokenizer, model_args):
    if model_args.export_quantization_method == "gptq":
        from optimum.gptq import GPTQQuantizer

        quantizer = GPTQQuantizer(
            bits=model_args.export_quantization_bit,  # 4 或 8
            dataset=model_args.export_quantization_dataset,
            group_size=128,
        )

        quantized_model = quantizer.quantize_model(model, tokenizer)
        quantized_model.save_quantized(model_args.export_dir)
        tokenizer.save_pretrained(model_args.export_dir)
```

GPTQ 量化需要校准数据集（calibration dataset）来计算最优量化参数，通常使用 `c4` 或 `wikitext2` 等通用语料。量化过程逐层进行，通过最小化量化误差来确定每组权重的缩放因子。

### 19.3.4 AWQ 量化导出

AWQ（Activation-aware Weight Quantization）通过分析激活值分布来保护重要权重通道，在同等位宽下通常能获得更好的量化质量：

```python
    elif model_args.export_quantization_method == "awq":
        from awq import AutoAWQForCausalLM

        awq_model = AutoAWQForCausalLM.from_pretrained(
            model_args.model_name_or_path
        )
        awq_model.quantize(
            tokenizer,
            quant_config={
                "w_bit": model_args.export_quantization_bit,
                "q_group_size": 128,
                "zero_point": True,
            }
        )
        awq_model.save_quantized(model_args.export_dir)
```

## 19.4 模型分片保存

大型模型（如 70B 参数）的权重文件可能超过 100GB，单文件存储和传输都不现实。分片保存策略将权重按照 `max_shard_size` 参数分割：

```python
# save_pretrained 内部的分片逻辑
def _shard_checkpoint(state_dict, max_shard_size="5GB"):
    sharded_state_dict = {}
    current_shard = {}
    current_shard_size = 0
    shard_index = 0

    for key, tensor in state_dict.items():
        tensor_size = tensor.numel() * tensor.element_size()

        if current_shard_size + tensor_size > max_shard_size_bytes:
            sharded_state_dict[f"model-{shard_index:05d}.safetensors"] = current_shard
            current_shard = {}
            current_shard_size = 0
            shard_index += 1

        current_shard[key] = tensor
        current_shard_size += tensor_size

    return sharded_state_dict
```

索引文件 `model.safetensors.index.json` 记录了每个参数名到分片文件的映射关系，加载时据此定位和读取各分片。

## 19.5 Tokenizer 与配置文件的同步导出

完整的模型导出不仅包含权重文件，还需要同步导出 tokenizer 和模型配置。这些文件确保模型加载时能正确初始化分词器和模型架构：

```python
def save_model_artifacts(model, tokenizer, output_dir):
    # 导出 tokenizer 相关文件
    # tokenizer.json, tokenizer_config.json, special_tokens_map.json
    tokenizer.save_pretrained(output_dir)

    # 导出模型配置
    # config.json 包含架构参数：hidden_size, num_layers, vocab_size 等
    model.config.save_pretrained(output_dir)

    # 导出 generation_config（生成参数默认值）
    if hasattr(model, "generation_config"):
        model.generation_config.save_pretrained(output_dir)
```

## 19.6 Push to Hub 与模型卡片

LLaMA-Factory 支持将导出的模型直接推送到 HuggingFace Hub。通过设置 `export_hub_model_id` 参数，导出完成后自动上传：

```python
def push_to_hub(model, tokenizer, model_args):
    if model_args.export_hub_model_id:
        model.push_to_hub(
            model_args.export_hub_model_id,
            token=model_args.hf_hub_token,
            private=True,
        )
        tokenizer.push_to_hub(
            model_args.export_hub_model_id,
            token=model_args.hf_hub_token,
        )
```

系统还会自动生成模型卡片（`README.md`），记录训练参数、基础模型信息、微调方法等元数据，方便后续模型的追溯和复现。

## 19.7 导出后的验证与测试

导出完成后，建议进行基本的验证测试，确保合并和导出过程没有引入错误。验证方法包括：加载导出的模型进行简单的文本生成，对比导出前后模型在相同输入上的输出是否一致，以及在评估基准上运行快速测试。这些步骤能够有效捕获导出过程中可能出现的权重损坏或配置错误等问题。
