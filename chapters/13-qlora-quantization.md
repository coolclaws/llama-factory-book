# 第13章 QLoRA 量化

## 13.1 量化训练的核心思想

QLoRA（Quantized Low-Rank Adaptation）将模型量化与 LoRA 微调相结合，在几乎不损失精度的情况下大幅降低显存占用。其核心思想是：将预训练模型的权重量化为 4-bit 或 8-bit 存储，同时在量化后的模型上附加全精度的 LoRA 适配器进行训练。LLaMA-Factory 通过封装 `bitsandbytes` 库实现了对 QLoRA 的完整支持。

在源码中，量化配置的入口位于模型加载阶段。当用户指定 `quantization_bit` 参数时，框架会自动构建相应的量化配置：

```python
def get_quantization_config(model_args):
    if model_args.quantization_bit is not None:
        if model_args.quantization_method == "bitsandbytes":
            if model_args.quantization_bit == 4:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=model_args.compute_dtype,
                    bnb_4bit_use_double_quant=model_args.double_quantization,
                    bnb_4bit_quant_type=model_args.quantization_type,  # "nf4" or "fp4"
                )
            elif model_args.quantization_bit == 8:
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        return quantization_config
    return None
```

## 13.2 BitsAndBytesConfig 配置详解

### 13.2.1 4-bit 量化与 NF4 数据类型

NF4（NormalFloat4）是 QLoRA 论文提出的一种信息论最优的 4-bit 数据类型。与传统的 FP4 相比，NF4 假设权重服从正态分布，通过对正态分布的分位数进行均匀划分来确定量化区间，从而在 4-bit 精度下获得更好的信息保留。

LLaMA-Factory 默认采用 NF4 量化类型，这体现在 `quantization_type` 参数的默认值设置中。NF4 在实际实验中通常优于 FP4，尤其是在大语言模型的权重分布场景下。

### 13.2.2 双重量化

双重量化（Double Quantization）是 QLoRA 的另一项关键优化。常规量化中，每个量化块（通常 64 个参数为一组）需要一个 FP32 的缩放因子（scale），这部分元数据本身占据了可观的显存。双重量化对这些缩放因子进行二次量化，将其从 FP32 压缩到 FP8，进一步节省约 0.37 bit/参数的显存开销。

```python
# 双重量化的配置非常简洁
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,  # 启用双重量化
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
```

在 LLaMA-Factory 的参数体系中，`double_quantization` 默认开启，这是经过充分验证的最佳默认配置。

## 13.3 量化模型的 LoRA 训练流程

### 13.3.1 prepare_model_for_kbit_training 的作用

加载量化模型后，不能直接进行训练。`peft` 库提供的 `prepare_model_for_kbit_training()` 函数承担了关键的准备工作：

```python
from peft import prepare_model_for_kbit_training

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=training_args.gradient_checkpointing,
)
```

该函数执行以下操作：第一，冻结所有量化层的参数，确保量化权重在训练过程中不被更新；第二，将量化层的输出转换为 FP32，保证梯度计算的数值稳定性；第三，启用输入梯度计算（`enable_input_require_grads`），使得 LoRA 层能够接收到梯度回传；第四，可选地启用梯度检查点以进一步节省显存。

### 13.3.2 计算精度的管理

QLoRA 训练中存在多种精度共存的情况：模型权重以 4-bit 存储，计算时反量化为 `compute_dtype`（通常是 BF16 或 FP16），LoRA 适配器以全精度（FP32 或 BF16）维护，而梯度累积和优化器状态保持 FP32。LLaMA-Factory 在 `_configure_quantization` 方法中统一管理这些精度设置，确保各组件的数据类型一致性。

## 13.4 预量化模型的加载与微调

### 13.4.1 GPTQ 模型支持

GPTQ 是一种基于二阶信息的后训练量化方法，通过近似 Hessian 矩阵逐层量化权重。LLaMA-Factory 通过 `auto-gptq` 或 `transformers` 内置的 GPTQ 支持加载此类模型：

```python
if model_args.quantization_method == "gptq":
    quantization_config = GPTQConfig(
        bits=model_args.quantization_bit,
        use_exllama=False,  # 训练时需关闭 ExLlama 内核
    )
```

使用 GPTQ 模型进行 LoRA 微调时，需要注意关闭 ExLlama 推理内核，因为该内核不支持梯度计算。LLaMA-Factory 会自动处理这一细节。

### 13.4.2 AWQ 与其他量化方案

AWQ（Activation-aware Weight Quantization）通过分析激活值分布来确定权重的重要性，对关键通道保留更高精度。LLaMA-Factory 同样支持 AWQ 预量化模型的加载。此外，框架还扩展了对 AQLM（Additive Quantization for Language Models）和 EETQ（Easy and Efficient Quantization）等新兴量化方案的支持，这些方案各有其适用场景。

```python
# 量化方法的统一调度
QUANTIZATION_METHODS = {
    "bitsandbytes": _configure_bnb,
    "gptq": _configure_gptq,
    "awq": _configure_awq,
    "aqlm": _configure_aqlm,
}
```

## 13.5 显存节省对比与最佳实践

以 LLaMA-2-7B 模型为例进行显存对比分析：全精度（FP32）加载需要约 28GB 显存；FP16/BF16 半精度需要约 14GB；8-bit 量化降至约 7GB；4-bit NF4 量化（含双重量化）则仅需约 4.5GB。加上 LoRA 适配器和优化器状态，QLoRA 训练 7B 模型的总显存需求可控制在 8-10GB 左右，使单张消费级显卡即可完成训练。

量化训练的最佳实践包括：优先使用 NF4 数据类型并开启双重量化；`compute_dtype` 建议设为 BF16（在支持的硬件上），避免 FP16 可能出现的溢出问题；LoRA rank 可以适当增大（如 r=64）以弥补量化带来的表达能力损失；学习率通常需要略高于全精度 LoRA 训练，建议从 2e-4 开始调整。对于推理部署场景，可以先使用 QLoRA 微调，再将适配器合并到全精度模型后另行量化，以获得最佳推理性能。
