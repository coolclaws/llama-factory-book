# 第2章 仓库结构

## 2.1 顶层目录总览

LLaMA-Factory 仓库的顶层目录遵循标准 Python 项目规范，同时包含了大量面向用户的配置示例。整体结构如下：

```
LLaMA-Factory/
├── src/llamafactory/     # 核心源码包
├── examples/             # 训练配置示例（YAML）
├── data/                 # 内置数据集与 dataset_info.json
├── tests/                # 单元测试与集成测试
├── scripts/              # 辅助脚本（长度统计、导出等）
├── assets/               # 文档图片资源
├── pyproject.toml        # 项目元数据与依赖声明
├── Makefile              # 常用命令快捷入口
└── docker/               # Docker 构建文件
```

项目采用 `src` layout 的包结构，即源码位于 `src/llamafactory/` 而非顶层的 `llamafactory/`。这种布局的优势在于避免开发模式下直接导入源码目录导致的路径歧义。

## 2.2 核心源码包：src/llamafactory/

这是整个项目的核心，模块划分清晰，职责明确：

### 2.2.1 model/ —— 模型加载与适配

```
model/
├── __init__.py
├── loader.py          # load_model_and_tokenizer() 主入口
├── patcher.py         # 模型修补逻辑（Flash Attention、RoPE等）
├── adapter.py         # LoRA/QLoRA adapter 初始化与加载
├── model_utils/       # 各模型架构特定的工具函数
│   ├── misc.py
│   ├── quantization.py
│   ├── checkpointing.py
│   └── visual.py      # 多模态视觉模型支持
└── model_utils/unsloth.py  # Unsloth 加速集成
```

`loader.py` 是模型加载的唯一入口，所有训练和推理流程均通过此文件获取模型与 tokenizer 实例。

### 2.2.2 data/ —— 数据处理流水线

```
data/
├── __init__.py
├── loader.py          # get_dataset() 数据集加载入口
├── parser.py          # dataset_info.json 解析器
├── template.py        # Prompt 模板引擎（对话格式化）
├── preprocess.py      # 数据预处理（tokenize、对齐标签）
├── collator.py        # DataCollator 实现
├── aligner.py         # 偏好数据对齐处理
└── processors/        # 不同任务的数据处理器
    ├── supervised.py
    ├── pairwise.py
    ├── unsupervised.py
    └── processor_utils.py
```

`template.py` 是数据模块中最关键的文件之一，定义了数百种对话模板（如 ChatML、Alpaca、Llama-2-chat 等），确保不同模型使用正确的 prompt 格式。

### 2.2.3 train/ —— 训练工作流

```
train/
├── __init__.py
├── tuner.py           # run_exp() 训练总调度入口
├── sft/               # 监督微调
│   ├── trainer.py     # CustomSeq2SeqTrainer
│   └── workflow.py    # run_sft()
├── rm/                # 奖励模型训练
│   ├── trainer.py
│   └── workflow.py    # run_rm()
├── ppo/               # PPO 强化学习
│   ├── trainer.py
│   └── workflow.py    # run_ppo()
├── dpo/               # DPO/KTO/ORPO 偏好优化
│   ├── trainer.py
│   └── workflow.py    # run_dpo()
├── pt/                # 预训练（continual pre-training）
│   └── workflow.py    # run_pt()
└── callbacks.py       # 训练回调函数集合
```

每个训练方法都遵循相同的组织模式：`workflow.py` 负责编排流程，`trainer.py` 定义继承自 HuggingFace Trainer 的自定义训练器。

### 2.2.4 其他关键模块

- **hparams/**：五大参数数据类的定义与解析逻辑，使用 `dataclasses` 和 HfArgumentParser
- **eval/**：模型评估模块，支持 BLEU、ROUGE 等自动指标
- **chat/**：交互式对话模块，支持流式输出与多轮对话
- **api/**：兼容 OpenAI 格式的 RESTful API 服务器
- **webui/**：基于 Gradio 的 Web 可视化界面
- **extras/**：工具函数集合，包含日志、常量定义、环境变量处理等

## 2.3 入口文件

项目定义了两个核心入口：

```python
# __main__.py —— CLI 入口
# 当执行 python -m llamafactory 或 llamafactory-cli 时触发
def main():
    command = sys.argv[1]  # train / chat / export / eval / api / webui
    ...
```

```python
# launcher.py —— 分布式训练启动器
# 封装了 torchrun / deepspeed 的启动逻辑
def create_ds_config():
    ...
def launch():
    ...
```

命令行入口通过 `pyproject.toml` 中的 `[project.scripts]` 注册：

```toml
[project.scripts]
llamafactory-cli = "llamafactory.cli:main"
```

## 2.4 配置与示例：examples/ 目录

```
examples/
├── train_lora/         # LoRA 微调配置
│   ├── llama3_lora_sft.yaml
│   ├── qwen_lora_sft.yaml
│   └── ...
├── train_full/         # 全参数微调配置
├── train_qlora/        # QLoRA 配置
├── merge_lora/         # LoRA 权重合并
├── inference/          # 推理配置
└── README.md
```

每个 YAML 文件是一个完整的训练配置，可直接传入 `llamafactory-cli train` 命令执行。

## 2.5 依赖管理

`pyproject.toml` 采用分组可选依赖的设计：

```toml
[project.optional-dependencies]
torch = ["torch>=1.13.1"]
metrics = ["nltk", "rouge-chinese", "jieba"]
deepspeed = ["deepspeed>=0.10.0"]
vllm = ["vllm>=0.4.0"]
bitsandbytes = ["bitsandbytes>=0.39.0"]
```

这种设计允许用户按需安装组件，避免在轻量级使用场景中引入过多依赖。

## 2.6 测试结构

```
tests/
├── model/
│   └── test_loader.py
├── data/
│   └── test_parser.py
└── train/
    └── test_sft.py
```

测试模块镜像源码包的目录结构，主要覆盖数据加载、模型构建等核心路径的回归测试。项目通过 GitHub Actions 进行持续集成，在多种模型和训练配置组合上运行冒烟测试。

## 2.7 关键文件路径映射表

| 功能领域 | 核心文件路径 |
|---------|------------|
| 模型加载 | `src/llamafactory/model/loader.py` |
| 数据处理 | `src/llamafactory/data/loader.py` |
| 对话模板 | `src/llamafactory/data/template.py` |
| SFT 训练 | `src/llamafactory/train/sft/workflow.py` |
| DPO 训练 | `src/llamafactory/train/dpo/workflow.py` |
| 参数定义 | `src/llamafactory/hparams/` |
| Web 界面 | `src/llamafactory/webui/runner.py` |
| API 服务 | `src/llamafactory/api/app.py` |
| CLI 入口 | `src/llamafactory/cli.py` |
| 数据集注册 | `data/dataset_info.json` |
