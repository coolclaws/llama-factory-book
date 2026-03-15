# 第3章 架构设计

## 3.1 整体分层架构

LLaMA-Factory 的架构可以划分为四个层次，自上而下分别是：**接口层**、**工作流层**、**核心组件层**和**基础设施层**。这种分层设计使得各模块职责清晰，新增训练方法或模型支持时只需在对应层级扩展即可。

```
┌─────────────────────────────────────────────┐
│           接口层 (CLI / WebUI / API)          │
├─────────────────────────────────────────────┤
│      工作流层 (run_sft / run_dpo / run_ppo)    │
├─────────────────────────────────────────────┤
│   核心组件层 (Model / Data / Trainer / Hparams) │
├─────────────────────────────────────────────┤
│    基础设施层 (extras / logging / callbacks)    │
└─────────────────────────────────────────────┘
```

接口层负责与用户交互，工作流层编排训练流程，核心组件层提供模型加载、数据处理和训练器实现，基础设施层包含横切关注点如日志、常量和回调。

## 3.2 参数管理层（Hparams）

参数管理是 LLaMA-Factory 架构的基石。项目定义了五大参数数据类，通过 HuggingFace 的 `HfArgumentParser` 统一解析命令行参数和 YAML 配置文件：

### 3.2.1 五大参数类

```python
@dataclass
class ModelArguments:
    """模型相关参数"""
    model_name_or_path: str            # 模型路径或 HuggingFace Hub ID
    adapter_name_or_path: Optional[str] = None  # adapter 权重路径
    quantization_bit: Optional[int] = None      # 量化位数
    flash_attn: Literal["auto", "disabled", "sdpa", "fa2"] = "auto"
    rope_scaling: Optional[Literal["linear", "dynamic"]] = None
    ...

@dataclass
class DataArguments:
    """数据相关参数"""
    dataset: Optional[str] = None       # 数据集名称（逗号分隔）
    template: Optional[str] = None      # 对话模板名称
    max_samples: Optional[int] = None   # 最大样本数
    preprocessing_num_workers: int = 16
    ...

@dataclass
class FinetuningArguments:
    """微调方法相关参数"""
    stage: Literal["pt", "sft", "rm", "ppo", "dpo", "kto"] = "sft"
    finetuning_type: Literal["full", "lora", "freeze"] = "lora"
    lora_rank: int = 8
    lora_target: Optional[str] = None   # LoRA 目标模块
    pref_loss: Literal["sigmoid", "hinge", "ipo", "kto", "orpo"] = "sigmoid"
    ...
```

另外两个参数类是 `TrainingArguments`（继承自 HuggingFace 的同名类，扩展了分布式和性能相关选项）和 `GeneratingArguments`（控制文本生成时的温度、top-p 等采样参数）。

### 3.2.2 参数解析流程

参数解析的核心逻辑位于 `hparams/parser.py`：

```python
def get_train_args(args=None):
    parser = HfArgumentParser((
        ModelArguments,
        DataArguments,
        TrainingArguments,
        FinetuningArguments,
        GeneratingArguments,
    ))
    # 支持从 YAML 文件或命令行参数解析
    if args is not None and args[0].endswith(".yaml"):
        model_args, data_args, training_args, finetuning_args, generating_args = \
            parser.parse_yaml_file(os.path.abspath(args[0]))
    else:
        model_args, data_args, training_args, finetuning_args, generating_args = \
            parser.parse_args_into_dataclasses(args)
    # 参数后处理与校验
    _verify_model_args(model_args, finetuning_args)
    ...
    return model_args, data_args, training_args, finetuning_args, generating_args
```

这套参数体系的设计巧妙之处在于：YAML 配置和命令行参数可以混合使用，命令行参数可以覆盖 YAML 中的同名字段，兼顾了配置文件的可管理性和命令行的灵活性。

## 3.3 工厂模式的应用

### 3.3.1 模型创建工厂

模型加载遵循工厂模式，根据 `FinetuningArguments.stage` 和模型类型决定实例化哪种模型类：

```python
def load_model(model_args, finetuning_args, is_trainable=True):
    if finetuning_args.stage == "rm":
        model = AutoModelForSequenceClassification.from_pretrained(...)
    else:
        model = AutoModelForCausalLM.from_pretrained(...)

    # 根据 finetuning_type 决定是否注入 adapter
    if finetuning_args.finetuning_type == "lora":
        model = init_adapter(model, model_args, finetuning_args)

    return model
```

### 3.3.2 训练器创建工厂

训练调度入口 `tuner.py` 中的 `run_exp()` 函数充当训练器工厂，根据 `stage` 参数分发到对应的工作流：

```python
def run_exp(args=None):
    model_args, data_args, training_args, finetuning_args, generating_args = \
        get_train_args(args)

    if finetuning_args.stage == "pt":
        run_pt(model_args, data_args, training_args, finetuning_args)
    elif finetuning_args.stage == "sft":
        run_sft(model_args, data_args, training_args, finetuning_args, generating_args)
    elif finetuning_args.stage == "rm":
        run_rm(model_args, data_args, training_args, finetuning_args)
    elif finetuning_args.stage == "ppo":
        run_ppo(model_args, data_args, training_args, finetuning_args, generating_args)
    elif finetuning_args.stage == "dpo":
        run_dpo(model_args, data_args, training_args, finetuning_args)
    ...
```

这种显式的条件分发虽然简单，但在当前训练方法数量有限的场景下比注册表模式更直观，也便于调试。

## 3.4 插件化的 Adapter 设计

Adapter 层的设计体现了策略模式的思想。`model/adapter.py` 根据 `finetuning_type` 参数选择不同的适配策略：

```python
def init_adapter(model, model_args, finetuning_args, is_trainable):
    if finetuning_args.finetuning_type == "full":
        # 全参数微调，不注入 adapter
        _setup_full_tuning(model, finetuning_args)
    elif finetuning_args.finetuning_type == "freeze":
        # 冻结部分层，只训练顶部 N 层
        _setup_freeze_tuning(model, finetuning_args)
    elif finetuning_args.finetuning_type == "lora":
        # 注入 LoRA adapter
        model = _setup_lora_tuning(model, model_args, finetuning_args, is_trainable)
    return model
```

LoRA 的具体配置通过 PEFT 库实现，支持细粒度控制目标模块（`lora_target`）、秩（`lora_rank`）、缩放因子（`lora_alpha`）和 dropout。

## 3.5 数据流向

一次完整的 SFT 训练，数据流经以下环节：

1. **数据集注册**：`dataset_info.json` 声明数据集的路径、格式和字段映射
2. **数据加载**：`data/loader.py` 中的 `get_dataset()` 通过 HuggingFace Datasets 加载原始数据
3. **格式对齐**：`data/aligner.py` 将不同格式的数据统一为内部的 `(prompt, response, system, history)` 四元组
4. **模板应用**：`data/template.py` 根据模型的对话格式将四元组转换为完整的输入文本
5. **分词处理**：`data/preprocess.py` 将文本 tokenize 并生成 `input_ids` 和 `labels`
6. **批次组装**：`data/collator.py` 中的 `DataCollator` 将样本 padding 为等长批次
7. **训练消费**：Trainer 的 DataLoader 迭代批次数据进行前向传播和参数更新

## 3.6 模块间依赖关系

LLaMA-Factory 的模块依赖遵循单向原则：上层依赖下层，同层模块之间尽量避免耦合。具体而言：

- **train/** 依赖 **model/**、**data/** 和 **hparams/**
- **model/** 依赖 **hparams/** 和 **extras/**
- **data/** 依赖 **hparams/** 和 **extras/**
- **webui/** 依赖 **train/**（通过子进程调用）和 **chat/**
- **api/** 依赖 **model/** 和 **chat/**
- **extras/** 不依赖任何业务模块，是纯粹的工具层

值得注意的是，WebUI 模块通过启动独立子进程执行训练，而非直接在同一进程中调用 `run_exp()`。这种设计的好处是训练进程的崩溃不会影响 Web 界面的稳定性，同时也避免了 GPU 显存在界面进程中的占用。
