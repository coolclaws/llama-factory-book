# 第5章 数据集处理

## 5.1 数据集注册与配置体系

LLaMA-Factory 的数据集管理集中在 `src/llamafactory/data/` 模块中，其核心设计理念是通过声明式配置实现数据集的灵活注册，而非硬编码数据加载逻辑。

### 5.1.1 dataset_info.json 配置格式

所有可用数据集都通过 `dataset_info.json` 文件进行注册。每个数据集条目包含以下关键字段：

```python
# dataset_info.json 中的典型条目结构
{
  "alpaca_zh": {
    "hf_hub_url": "silk-road/alpaca-data-gpt4-chinese",
    "formatting": "alpaca",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output"
    }
  },
  "my_custom_dataset": {
    "file_name": "data/my_data.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "conversations",
      "system": "system_prompt"
    },
    "tags": {
      "role_tag": "from",
      "content_tag": "value",
      "user_tag": "human",
      "assistant_tag": "gpt"
    }
  }
}
```

该配置支持三种数据来源：`hf_hub_url` 指向 HuggingFace Hub 仓库，`script_url` 指定加载脚本，`file_name` 则指向本地文件路径。这种设计使得切换数据源只需修改配置，无需改动代码。

### 5.1.2 DatasetAttr 数据类

框架使用 `DatasetAttr` 数据类来承载解析后的数据集元信息：

```python
@dataclass
class DatasetAttr:
    """数据集属性的结构化表示"""
    load_from: str                    # 加载来源：hf_hub / script / file
    dataset_name: str                 # 数据集名称或路径
    formatting: str = "alpaca"        # 数据格式：alpaca / sharegpt
    subset: Optional[str] = None      # 数据集子集
    ranking: bool = False             # 是否为偏好排序数据
    # 字段映射
    prompt: str = "instruction"
    query: str = "input"
    response: str = "output"
    history: Optional[str] = None
    messages: str = "conversations"
    system: Optional[str] = None
    # sharegpt 格式的角色标签
    role_tag: str = "from"
    content_tag: str = "value"
    user_tag: str = "human"
    assistant_tag: str = "gpt"
```

`DatasetAttr` 的设计体现了数据与逻辑分离的原则。通过将所有可变配置收敛到数据类中，下游处理逻辑可以用统一的接口处理不同格式的数据集。

## 5.2 支持的数据格式

### 5.2.1 Alpaca 格式

Alpaca 格式是最基础的指令微调数据格式，每条样本包含 `instruction`、`input`、`output` 三个字段：

```python
# Alpaca 格式示例
{
  "instruction": "将以下句子翻译为英文",
  "input": "今天天气很好",
  "output": "The weather is nice today."
}
```

框架在加载时将 `instruction` 和 `input` 拼接为完整的用户输入。若 `input` 为空字符串，则仅使用 `instruction`。这种拼接逻辑位于预处理阶段，保证了模板系统能以统一格式接收数据。

### 5.2.2 ShareGPT 格式

ShareGPT 格式支持多轮对话，以消息列表的形式组织数据：

```python
# ShareGPT 格式示例
{
  "conversations": [
    {"from": "human", "value": "什么是机器学习？"},
    {"from": "gpt", "value": "机器学习是人工智能的一个分支..."},
    {"from": "human", "value": "请举一个具体的例子"},
    {"from": "gpt", "value": "以垃圾邮件过滤为例..."}
  ]
}
```

ShareGPT 格式中的角色标签（`from`/`value`）可通过 `tags` 配置自定义映射，这使得框架能兼容各种变体格式。

### 5.2.3 Preference 偏好数据

偏好数据用于奖励模型训练和 DPO，包含 chosen（优选）和 rejected（劣选）两个回复：

```python
# 偏好数据格式
{
  "instruction": "解释量子计算",
  "chosen": "量子计算利用量子力学原理...",
  "rejected": "量子计算就是很快的计算机..."
}
```

当 `DatasetAttr.ranking` 设为 `True` 时，数据加载流程会自动切换到偏好数据处理分支。

## 5.3 数据集加载机制

### 5.3.1 与 HuggingFace datasets 的集成

数据加载的核心入口是 `get_dataset()` 函数，它根据 `DatasetAttr` 中的 `load_from` 字段选择不同的加载策略：

```python
def get_dataset(dataset_attr: DatasetAttr, model_args, ...) -> Dataset:
    """统一的数据集加载入口"""
    if dataset_attr.load_from == "hf_hub":
        dataset = load_dataset(
            path=dataset_attr.dataset_name,
            split=data_args.split,
            token=model_args.hf_hub_token,
            streaming=data_args.streaming,
        )
    elif dataset_attr.load_from == "file":
        # 根据文件扩展名自动选择加载器
        # 支持 json, jsonl, csv, parquet 等格式
        data_path = os.path.join(data_args.dataset_dir, dataset_attr.dataset_name)
        dataset = load_dataset(
            _get_file_extension(data_path),
            data_files=data_path,
            split=data_args.split,
        )
    return dataset
```

这层封装的价值在于屏蔽了不同数据来源的差异。无论数据来自 HuggingFace Hub 还是本地文件，下游代码都以统一的 `Dataset` 对象进行操作。

### 5.3.2 字段映射（Column Mapping）

加载数据后，框架通过 `convert_alpaca` 或 `convert_sharegpt` 函数进行字段映射，将原始字段名称统一为内部标准格式。这一步由 `align_dataset()` 函数协调：

```python
def align_dataset(dataset, dataset_attr, data_args):
    """将不同格式的数据集对齐为统一的内部表示"""
    if dataset_attr.formatting == "alpaca":
        convert_func = partial(convert_alpaca, dataset_attr=dataset_attr)
    else:
        convert_func = partial(convert_sharegpt, dataset_attr=dataset_attr)
    # 使用 map 操作进行批量转换
    return dataset.map(convert_func, remove_columns=column_names)
```

## 5.4 多数据集混合与缓存策略

### 5.4.1 Interleave 混合训练

当用户指定多个数据集时，框架通过 `interleave_datasets()` 将它们按比例混合。混合策略支持两种模式：

- **概率采样**（`mix_strategy="concat"`）：直接拼接所有数据集
- **交错采样**（`mix_strategy="interleave"`）：按概率从不同数据集中轮流抽取样本

```python
if len(all_datasets) > 1:
    if data_args.mix_strategy == "interleave":
        dataset = interleave_datasets(
            all_datasets,
            probabilities=data_args.interleave_probs,
            stopping_strategy="all_exhausted",
        )
    else:
        dataset = concatenate_datasets(all_datasets)
```

交错采样策略在处理数据量差异较大的数据集时尤为重要——它能防止小数据集在训练早期就被耗尽，确保模型在整个训练过程中都能接触到各类数据。

### 5.4.2 数据预处理与缓存

预处理结果默认通过 HuggingFace datasets 的 Arrow 缓存机制进行持久化。首次处理后的数据会缓存在 `~/.cache/huggingface/datasets/` 目录下，后续加载可直接读取缓存。若需强制重新处理，可设置 `overwrite_cache=True`。对于流式加载（`streaming=True`），则跳过缓存直接逐条处理，适用于超大规模数据集的场景。
