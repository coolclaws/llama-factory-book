# 第12章 LoRA 适配器

## 12.1 LoRA 原理回顾

LoRA（Low-Rank Adaptation）的核心思想是：预训练模型的权重更新矩阵具有低秩特性。对于一个预训练权重矩阵 $W \in \mathbb{R}^{d \times k}$，LoRA 将其更新分解为两个低秩矩阵的乘积 $\Delta W = BA$，其中 $B \in \mathbb{R}^{d \times r}$，$A \in \mathbb{R}^{r \times k}$，秩 $r \ll \min(d, k)$。这一分解将可训练参数量从 $d \times k$ 降低到 $(d + k) \times r$，在保持模型性能的同时大幅减少了显存占用和计算开销。

## 12.2 adapter.py 核心分析

LoRA 适配器的核心逻辑位于 `src/llamafactory/model/adapter.py`，该文件负责适配器的初始化、加载和配置：

```python
def init_adapter(
    config: "PretrainedConfig",
    model: "PreTrainedModel",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool,
) -> "PreTrainedModel":
    """初始化并应用适配器到模型"""
    if finetuning_args.finetuning_type == "lora":
        model = _apply_lora(config, model, model_args, finetuning_args, is_trainable)
    elif finetuning_args.finetuning_type == "full":
        model = _apply_full(model, finetuning_args, is_trainable)
    elif finetuning_args.finetuning_type == "freeze":
        model = _apply_freeze(model, finetuning_args, is_trainable)
    return model
```

`init_adapter()` 是适配器系统的入口函数，根据 `finetuning_type` 参数分发到不同的适配方案。这种策略模式的设计使得新增微调方法变得简单直接。

## 12.3 PEFT 库集成与 LoraConfig 参数映射

LLaMA-Factory 通过 PEFT（Parameter-Efficient Fine-Tuning）库来实现 LoRA，核心配置映射如下：

```python
def _apply_lora(config, model, model_args, finetuning_args, is_trainable):
    if is_trainable:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=finetuning_args.lora_rank,
            lora_alpha=finetuning_args.lora_alpha,
            lora_dropout=finetuning_args.lora_dropout,
            target_modules=_get_target_modules(config, finetuning_args),
            modules_to_save=finetuning_args.additional_target,
            use_rslora=finetuning_args.use_rslora,
            use_dora=finetuning_args.use_dora,
        )
        model = get_peft_model(model, lora_config)
    else:
        # 推理模式：加载预训练的 adapter 权重
        model = PeftModel.from_pretrained(model, model_args.adapter_name_or_path)
    return model
```

### 12.3.1 关键参数详解

**lora_rank（r）**：低秩分解的秩，决定了适配器的容量。较小的秩（如 8 或 16）适合简单任务或数据量较少的场景，较大的秩（如 64 或 128）则能捕获更复杂的知识。秩的选择直接影响可训练参数量：对于维度为 4096 的权重矩阵，秩为 8 时 LoRA 参数量仅为全量微调的 0.39%。

**lora_alpha**：缩放因子，控制 LoRA 更新的幅度。实际缩放比例为 `lora_alpha / lora_rank`。常见的设置是 `lora_alpha = 2 * lora_rank`，使缩放因子为 2。这一参数与学习率共同决定了微调的激进程度。

**lora_dropout**：应用在 LoRA 层的 dropout 比率，用于正则化防止过拟合。通常设置为 0.05 至 0.1 之间，在数据量充足时可设为 0。

## 12.4 target_modules 的自动检测

LLaMA-Factory 实现了智能的目标模块检测机制：

```python
def _get_target_modules(config, finetuning_args):
    if finetuning_args.lora_target == "all":
        # 自动检测所有线性层
        target_modules = find_all_linear_modules(model, finetuning_args)
        return target_modules
    else:
        # 使用用户指定的模块列表
        return finetuning_args.lora_target.split(",")

def find_all_linear_modules(model, finetuning_args):
    """遍历模型，找到所有可应用 LoRA 的线性层"""
    linear_modules = set()
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)):
            # 排除 lm_head 等特殊层
            base_name = name.split(".")[-1]
            if base_name not in ["lm_head", "embed_tokens"]:
                linear_modules.add(base_name)
    return list(linear_modules)
```

当 `lora_target` 设置为 `"all"` 时，系统自动扫描模型中所有线性层（包括量化后的线性层），排除嵌入层和语言模型头后，将剩余的所有线性层作为 LoRA 目标。这一设计对于不同架构的模型具有良好的通用性。对于 LLaMA 系列模型，常见的目标模块包括 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj` 和 `down_proj`。

## 12.5 多 Adapter 加载与切换

LLaMA-Factory 支持同时加载多个 LoRA adapter 并在推理时动态切换：

```python
def load_multiple_adapters(model, adapter_paths):
    """加载多个 adapter 到同一基座模型"""
    for i, adapter_path in enumerate(adapter_paths):
        adapter_name = f"adapter_{i}"
        model.load_adapter(adapter_path, adapter_name=adapter_name)
    return model

# 推理时切换 adapter
model.set_adapter("adapter_0")  # 切换到第一个 adapter
output_1 = model.generate(inputs)

model.set_adapter("adapter_1")  # 切换到第二个 adapter
output_2 = model.generate(inputs)
```

多 adapter 架构使得同一基座模型可以服务不同的任务场景，每个 adapter 仅占用少量额外显存。

## 12.6 Adapter 合并

训练完成后，可以将 LoRA adapter 合并回基座模型以消除推理时的额外延迟：

```python
def merge_adapter(model, model_args, finetuning_args):
    """将 LoRA 权重合并到基座模型"""
    model = PeftModel.from_pretrained(
        model, model_args.adapter_name_or_path
    )
    model = model.merge_and_unload()
    # 合并后的模型与原始架构完全一致
    model.save_pretrained(model_args.export_dir)
```

`merge_and_unload()` 执行的操作在数学上等价于 $W' = W + BA$，将低秩更新直接加到原始权重上。合并后的模型不再依赖 PEFT 库，可以像普通模型一样部署和使用。

## 12.7 LoRA+ 实现

LoRA+ 的核心创新在于为矩阵 A 和矩阵 B 设置不同的学习率：

```python
def create_loraplus_optimizer(model, finetuning_args, training_args):
    """为 LoRA 的 A/B 矩阵创建不同学习率的优化器"""
    loraplus_lr_ratio = finetuning_args.loraplus_lr_ratio

    param_groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_B" in name:
            # B 矩阵使用基础学习率
            param_groups.append({"params": [param], "lr": training_args.learning_rate})
        elif "lora_A" in name:
            # A 矩阵使用较高学习率
            param_groups.append({
                "params": [param],
                "lr": training_args.learning_rate * loraplus_lr_ratio
            })

    optimizer = torch.optim.AdamW(param_groups)
    return optimizer
```

研究表明，矩阵 A 的最优学习率通常高于矩阵 B。`loraplus_lr_ratio` 参数控制两者的比值，常见设置为 16 或 32。这一简单的调整可以在不增加参数量的前提下提升微调效果。

## 12.8 rsLoRA 支持

rsLoRA（Rank-Stabilized LoRA）修改了缩放因子的计算方式，使用 $\frac{\alpha}{\sqrt{r}}$ 替代标准的 $\frac{\alpha}{r}$：

```python
# 在 PEFT 的 LoraConfig 中启用
lora_config = LoraConfig(
    r=64,
    lora_alpha=64,
    use_rslora=True,  # 启用 rank-stabilized 缩放
    ...
)
```

这一改进使得在增加秩时模型行为更加稳定。在标准 LoRA 中，增大秩会导致有效更新幅度成比例缩小，而 rsLoRA 通过平方根缩放缓解了这一问题，使得不同秩设置之间的超参数迁移更加容易。

## 12.9 DoRA 集成

DoRA（Weight-Decomposed Low-Rank Adaptation）将权重更新分解为方向和幅度两个分量：

```python
lora_config = LoraConfig(
    r=finetuning_args.lora_rank,
    use_dora=finetuning_args.use_dora,  # 启用 DoRA
    ...
)
```

DoRA 在数学上将权重矩阵分解为 $W = m \cdot \frac{V}{||V||}$，其中 $m$ 是幅度向量，$V$ 是方向矩阵。LoRA 仅应用于方向分量 $V$，而幅度 $m$ 作为独立参数学习。这种分解使得 LoRA 的微调行为更接近全量微调，在多项基准测试中展现了优于标准 LoRA 的性能。

## 12.10 GaLore 优化器支持

GaLore（Gradient Low-Rank Projection）提供了一种与 LoRA 互补的参数高效训练方案：

```python
def setup_galore_optimizer(model, training_args, finetuning_args):
    """配置 GaLore 优化器"""
    galore_params = []
    regular_params = []
    for name, param in model.named_parameters():
        if any(target in name for target in finetuning_args.galore_target):
            galore_params.append(param)
        else:
            regular_params.append(param)

    optimizer = GaLoreAdamW(
        [{"params": galore_params, "rank": finetuning_args.galore_rank,
          "update_proj_gap": finetuning_args.galore_update_interval},
         {"params": regular_params}],
        lr=training_args.learning_rate,
    )
    return optimizer
```

与 LoRA 在模型结构层面引入低秩约束不同，GaLore 在优化器层面对梯度进行低秩投影，从而在全量参数更新的框架下实现显存高效训练。GaLore 的核心参数包括投影秩 `galore_rank` 和投影矩阵更新间隔 `galore_update_interval`。两者的结合为大模型微调提供了灵活的显存-性能权衡方案。
