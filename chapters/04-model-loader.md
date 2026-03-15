# 第4章 模型加载器

## 4.1 模块概览

`src/llamafactory/model/` 是 LLaMA-Factory 的模型层，负责模型和 tokenizer 的加载、修补与适配。该模块的设计目标是将数十种模型架构的差异封装在统一的加载接口之后，使上层训练和推理代码无需关心底层模型的具体实现。

核心文件 `loader.py` 暴露的唯一公共接口 `load_model_and_tokenizer()` 是整个训练流水线的起点，返回一个经过完整配置的 `(model, tokenizer)` 元组。

## 4.2 load_model_and_tokenizer() 函数流程

该函数的执行流程可以分为六个阶段：

```python
def load_model_and_tokenizer(
    model_args: ModelArguments,
    finetuning_args: FinetuningArguments,
    is_trainable: bool = True,
    add_valuehead: bool = False,
) -> tuple:
    # 阶段 1：加载 tokenizer
    tokenizer = load_tokenizer(model_args)

    # 阶段 2：配置模型加载参数
    config = load_config(model_args)

    # 阶段 3：修补模型配置（Flash Attention、RoPE 等）
    patch_config(config, model_args)

    # 阶段 4：实例化模型
    model = load_model(model_args, finetuning_args, config, is_trainable)

    # 阶段 5：应用模型后处理修补
    patch_model(model, tokenizer, model_args, is_trainable)

    # 阶段 6：初始化 adapter（如有需要）
    model = init_adapter(model, model_args, finetuning_args, is_trainable)

    # 阶段 6.5：PPO 场景下添加 value head
    if add_valuehead:
        model = AutoModelForCausalLMWithValueHead.from_pretrained(model)

    return model, tokenizer
```

### 4.2.1 阶段细节

每个阶段承担特定职责并处理可能的异常情况。阶段 1 的 tokenizer 加载需要处理不同模型的特殊 token 差异；阶段 3 的配置修补决定了实际使用的注意力实现和位置编码方案；阶段 5 的模型修补执行运行时的猴子补丁操作。

## 4.3 模型类型判断与分发逻辑

模型实例化的核心分发发生在 `load_model()` 内部：

```python
def load_model(model_args, finetuning_args, config, is_trainable):
    init_kwargs = _get_init_kwargs(model_args)

    # 根据训练阶段选择模型类
    if finetuning_args.stage == "rm":
        # 奖励模型使用序列分类头
        model_class = AutoModelForSequenceClassification
        init_kwargs["num_labels"] = 1  # 标量奖励值
    else:
        # 其他场景使用因果语言模型
        model_class = AutoModelForCausalLM

    # 处理量化加载
    if model_args.quantization_bit is not None:
        if model_args.quantization_method == "bitsandbytes":
            init_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=(model_args.quantization_bit == 4),
                load_in_8bit=(model_args.quantization_bit == 8),
                bnb_4bit_compute_dtype=model_args.compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

    model = model_class.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        **init_kwargs,
    )
    return model
```

`AutoModelForCausalLM` 和 `AutoModelForSequenceClassification` 是 HuggingFace Transformers 提供的自动模型类，它们根据 `config.json` 中的 `model_type` 字段自动选择正确的模型实现。

## 4.4 Tokenizer 加载与特殊 Token 处理

Tokenizer 的加载看似简单，实际包含大量细节处理：

```python
def load_tokenizer(model_args):
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        use_fast=True,  # 优先使用 Rust 实现的快速分词器
        trust_remote_code=model_args.trust_remote_code,
        padding_side="right",  # 训练时右填充
    )

    # 关键：确保 pad_token 存在
    if tokenizer.pad_token is None:
        if tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.pad_token = tokenizer.eos_token

    return tokenizer
```

### 4.4.1 pad_token 问题

许多开源模型（如 LLaMA 系列）的 tokenizer 并未定义 `pad_token`，但批量训练需要将不等长序列填充对齐。LLaMA-Factory 的策略是：优先使用 `unk_token` 作为 `pad_token`，如果 `unk_token` 也不存在则退化到 `eos_token`。

使用 `eos_token` 作为 `pad_token` 时需要特别注意：训练标签中必须将填充位置标记为 `IGNORE_INDEX`（-100），否则模型会错误地学习到在任意位置生成结束符。

### 4.4.2 特殊 Token 扩展

对于新增了特殊 token（如工具调用标记 `<|tool_call|>`）的模型，需要调用 `resize_token_embeddings()` 扩展嵌入矩阵：

```python
if len(tokenizer) > model.config.vocab_size:
    model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=64)
```

`pad_to_multiple_of=64` 确保词表大小对齐到 64 的倍数，这对 GPU 张量核心的矩阵运算效率有显著影响。

## 4.5 模型修补（Monkey-Patching）机制

`patcher.py` 中的 `patch_model()` 函数对加载后的模型执行一系列运行时修改。这些修补操作直接替换模型实例上的方法或属性：

```python
def patch_model(model, tokenizer, model_args, is_trainable):
    # 1. 修补生成配置
    if getattr(model, "generation_config", None) is not None:
        if model.generation_config.pad_token_id is None:
            model.generation_config.pad_token_id = tokenizer.pad_token_id

    # 2. 启用梯度检查点（减少显存占用）
    if is_trainable and model_args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

    # 3. 针对特定模型架构的修补
    _patch_for_specific_model(model, model_args)
```

这种猴子补丁的方式虽然不够优雅，但在面对快速迭代的模型生态时具有极高的灵活性——无需修改 Transformers 库的源码即可修复各类兼容性问题。

## 4.6 Flash Attention 2 集成

Flash Attention 是提升长序列训练性能的关键优化。LLaMA-Factory 通过 `model_args.flash_attn` 参数控制注意力实现的选择：

```python
def patch_config(config, model_args):
    if model_args.flash_attn == "fa2":
        config._attn_implementation = "flash_attention_2"
    elif model_args.flash_attn == "sdpa":
        config._attn_implementation = "sdpa"  # PyTorch 原生实现
    elif model_args.flash_attn == "disabled":
        config._attn_implementation = "eager"  # 标准实现
```

三种注意力实现的权衡：`flash_attention_2` 性能最优但需要额外安装 flash-attn 包且仅支持 fp16/bf16；`sdpa`（Scaled Dot-Product Attention）是 PyTorch 2.0+ 内置的优化实现，兼容性更好；`eager` 是无优化的朴素实现，主要用于调试。

## 4.7 RoPE 缩放配置

旋转位置编码（RoPE）的缩放允许模型在推理时处理超过训练长度的序列。LLaMA-Factory 支持两种缩放策略：

```python
if model_args.rope_scaling is not None:
    scaling_factor = model_args.model_max_length / getattr(config, "max_position_embeddings", 4096)
    if scaling_factor > 1.0:
        config.rope_scaling = {
            "type": model_args.rope_scaling,  # "linear" 或 "dynamic"
            "factor": scaling_factor,
        }
```

**线性缩放（linear）**：直接将位置索引除以缩放因子，简单但可能损失短序列的精度。**动态缩放（dynamic）**：使用 NTK-aware 的频率基数调整，在长序列外推和短序列保真之间取得更好的平衡。

## 4.8 模型精度控制

精度选择直接影响显存占用和训练稳定性：

```python
def _get_init_kwargs(model_args):
    kwargs = {}
    if model_args.compute_dtype:
        dtype_map = {
            "fp16": torch.float16,    # 显存减半，可能出现溢出
            "bf16": torch.bfloat16,   # 推荐 Ampere+ GPU 使用
            "fp32": torch.float32,    # 最稳定但显存占用最大
        }
        kwargs["torch_dtype"] = dtype_map[model_args.compute_dtype]

    # 设备映射策略
    if model_args.device_map:
        kwargs["device_map"] = model_args.device_map  # "auto" 自动分配多卡
    return kwargs
```

在实践中，bf16 是当前最推荐的训练精度：它具有与 fp32 相同的指数位宽（8 位），避免了 fp16 常见的梯度溢出问题，同时保持了与 fp16 相同的显存效率。

## 4.9 trust_remote_code 处理

部分模型（如 ChatGLM、Qwen）使用了自定义的模型代码，需要设置 `trust_remote_code=True` 才能加载。LLaMA-Factory 通过 `ModelArguments.trust_remote_code` 参数控制这一行为，并在多个加载点统一传递：

```python
# 传递到 config、tokenizer 和 model 的加载函数
config = AutoConfig.from_pretrained(
    model_args.model_name_or_path,
    trust_remote_code=model_args.trust_remote_code,
)
```

这一参数的默认值是 `False`，用户需要显式开启。这是出于安全考虑：远程代码可能包含任意 Python 执行逻辑，在生产环境中应当谨慎使用。
