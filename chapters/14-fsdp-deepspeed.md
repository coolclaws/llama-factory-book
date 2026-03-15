# 第14章 FSDP 与 DeepSpeed

## 14.1 分布式训练概述

当模型规模超过单卡显存容量，或者需要加速大规模训练时，分布式训练成为必然选择。LLaMA-Factory 通过与 HuggingFace Transformers 的 `Trainer` 深度集成，支持 FSDP 和 DeepSpeed 两大主流分布式训练框架。两者的核心思想相似——通过在多个 GPU 之间分片模型参数、梯度和优化器状态来降低单卡显存压力——但在实现细节和配置方式上各有特点。

## 14.2 FSDP 配置与使用

### 14.2.1 FSDP 基本原理

FSDP（Fully Sharded Data Parallel）是 PyTorch 原生提供的分布式训练方案。与传统 DDP（DistributedDataParallel）相比，DDP 在每张卡上维护完整的模型副本，仅对梯度进行全归约（all-reduce）；而 FSDP 将模型参数本身也进行分片，每张卡只持有参数的一个片段，在前向和反向计算时按需聚合。

### 14.2.2 分片策略详解

LLaMA-Factory 支持三种 FSDP 分片策略，通过 `fsdp` 参数配置：

```python
# 在训练参数中指定 FSDP 策略
training_args = TrainingArguments(
    fsdp="full_shard auto_wrap",  # 完全分片 + 自动包装
    fsdp_config={
        "fsdp_min_num_params": 1e6,
        "fsdp_transformer_layer_cls_to_wrap": "LlamaDecoderLayer",
    },
)
```

**FULL_SHARD** 是最激进的分片策略，将参数、梯度和优化器状态全部分片到各 GPU。前向计算时通过 all-gather 操作收集完整参数，计算完成后立即释放非本地分片；反向传播时同样先聚合参数再计算梯度，梯度计算后通过 reduce-scatter 操作同步并分片。这种策略提供最大的显存节省，但通信开销也最高。

**SHARD_GRAD_OP** 仅对梯度和优化器状态进行分片，保留完整的模型参数副本。该策略在显存节省和通信开销之间取得平衡，适用于模型能够装入单卡但优化器状态占用过大的场景。

**NO_SHARD** 等价于传统 DDP，不进行任何分片，主要用于调试和基准对比。

### 14.2.3 fsdp_config 参数详解

`fsdp_transformer_layer_cls_to_wrap` 是最关键的配置参数之一，它指定了 FSDP 自动包装的粒度。对于 LLaMA 模型，通常指定为 `LlamaDecoderLayer`，这意味着每个 Transformer 层作为一个 FSDP 单元独立管理。LLaMA-Factory 能够根据模型类型自动推断合适的包装层：

```python
def find_all_linear_modules(model):
    """识别模型中的线性层用于 FSDP 包装"""
    cls = torch.nn.Linear
    if isinstance(model, Bnb4BitLinear):
        cls = Bnb4BitLinear
    module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            module_names.add(name)
    return list(module_names)
```

## 14.3 DeepSpeed ZeRO 配置

### 14.3.1 ZeRO 三阶段对比

DeepSpeed 的 ZeRO（Zero Redundancy Optimizer）提供三个渐进式的优化阶段。**ZeRO Stage 1** 仅分片优化器状态，对于使用 Adam 优化器的场景，可将优化器相关显存降至原来的 1/N（N 为 GPU 数量）。**ZeRO Stage 2** 在 Stage 1 基础上增加梯度分片，进一步释放梯度占用的显存。**ZeRO Stage 3** 将参数也进行分片，功能上与 FSDP 的 FULL_SHARD 策略相当。

LLaMA-Factory 提供了预置的 DeepSpeed 配置模板：

```json
{
    "train_batch_size": "auto",
    "gradient_accumulation_steps": "auto",
    "gradient_clipping": "auto",
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": true
        },
        "allgather_partitions": true,
        "allgather_bucket_size": 5e8,
        "reduce_scatter": true,
        "reduce_bucket_size": 5e8,
        "overlap_comm": true,
        "contiguous_gradients": true
    },
    "bf16": {
        "enabled": "auto"
    }
}
```

### 14.3.2 Offload 策略

DeepSpeed 的 offload 功能允许将部分数据卸载到 CPU 内存甚至 NVMe 存储，以突破 GPU 显存的物理限制。CPU offload 将优化器状态和/或参数转移到主机内存，利用 PCIe 带宽在 CPU 和 GPU 之间传输数据。NVMe offload 则更进一步，将数据存储到高速 SSD 上，适用于 CPU 内存也不足的极端场景。

```json
{
    "zero_optimization": {
        "stage": 3,
        "offload_param": {
            "device": "cpu",
            "pin_memory": true
        },
        "offload_optimizer": {
            "device": "nvme",
            "nvme_path": "/local_nvme",
            "pin_memory": true
        }
    }
}
```

在 LLaMA-Factory 的源码中，DeepSpeed 配置通过 `deepspeed` 参数指定配置文件路径，框架会自动将 `"auto"` 占位符替换为实际训练参数值。

## 14.4 与 LoRA 结合使用的注意事项

分布式训练与 LoRA 结合时需要特别关注参数的分片和聚合行为。FSDP 场景下，LoRA 适配器的参数默认也会被分片，保存 checkpoint 时需要使用 `FULL_STATE_DICT` 或 `SHARDED_STATE_DICT` 策略来正确收集所有分片：

```python
# FSDP 下保存 LoRA 适配器的策略选择
fsdp_config = {
    "fsdp_state_dict_type": "FULL_STATE_DICT",  # 收集完整状态字典
    # 或使用 "SHARDED_STATE_DICT" 进行分片保存，加载时更高效
}
```

DeepSpeed ZeRO Stage 3 与 LoRA 结合时，由于参数被分片存储，`model.save_pretrained()` 需要先调用 `zero.GatheredParameters` 上下文管理器来聚合参数。LLaMA-Factory 的 `Trainer` 子类已封装了这一逻辑，用户无需手动处理。

## 14.5 多机多卡训练与性能调优

### 14.5.1 启动方式

LLaMA-Factory 支持多种分布式启动方式。单机多卡通过 `torchrun` 启动；多机场景则需要在每个节点上运行启动命令并指定主节点地址：

```bash
# 2 机 8 卡启动示例
torchrun --nproc_per_node=4 --nnodes=2 \
    --node_rank=0 --master_addr=192.168.1.1 --master_port=29500 \
    src/train.py --deepspeed ds_config.json ...
```

### 14.5.2 梯度检查点配置

梯度检查点（Gradient Checkpointing）是分布式训练中常用的显存优化技术。它在前向传播时只保留部分中间激活值，反向传播时重新计算被丢弃的部分。这种以时间换空间的策略在大模型训练中尤为重要。LLaMA-Factory 通过 `gradient_checkpointing` 参数统一控制，并兼容 FSDP 和 DeepSpeed 两种框架。

### 14.5.3 性能调优建议

通信效率方面，建议调整 `allgather_bucket_size` 和 `reduce_bucket_size` 参数，在通信延迟和带宽利用率之间取得平衡。开启 `overlap_comm` 可以将通信与计算重叠执行。对于 FSDP，`forward_prefetch` 和 `backward_prefetch` 参数控制预取行为，合理配置可以隐藏通信延迟。混合精度方面，BF16 是当前大模型训练的首选，它提供与 FP32 相同的数值范围，同时将显存占用减半。在 Ampere 及以上架构的 GPU 上，BF16 还能利用 TensorCore 实现显著的计算加速。
