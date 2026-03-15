# 第6章 数据管道

## 6.1 数据预处理 Pipeline 概览

数据从原始文本到可训练张量的转换，是 LLaMA-Factory 数据管道的核心职责。整个流程可概括为：原始数据 → 格式对齐 → 模板渲染 → Tokenization → 标签掩码 → 批次组装。这一 pipeline 的主入口位于 `preprocess.py`，各阶段通过函数组合的方式串联。

### 6.1.1 preprocess_supervised_dataset() 的实现

监督微调的数据预处理由 `preprocess_supervised_dataset()` 函数驱动：

```python
def preprocess_supervised_dataset(
    examples: Dict[str, List[Any]],
    template: Template,
    tokenizer: PreTrainedTokenizer,
    data_args: DataArguments,
) -> Dict[str, List]:
    """将对齐后的数据集转换为模型可消费的 input_ids 和 labels"""
    model_inputs = {"input_ids": [], "attention_mask": [], "labels": []}

    for i in range(len(examples["prompt"])):
        prompt = examples["prompt"][i]
        response = examples["response"][i]
        # 1. 通过模板系统编码对话
        input_ids, labels = template.encode_multiturn(
            tokenizer, prompt, response,
            system=examples["system"][i] if "system" in examples else None,
        )
        # 2. 截断至最大长度
        if len(input_ids) > data_args.cutoff_len:
            input_ids = input_ids[:data_args.cutoff_len]
            labels = labels[:data_args.cutoff_len]
        # 3. 收集结果
        model_inputs["input_ids"].append(input_ids)
        model_inputs["labels"].append(labels)
        model_inputs["attention_mask"].append([1] * len(input_ids))

    return model_inputs
```

该函数通过 `Dataset.map()` 以批处理方式执行，利用多进程加速。其设计将模板渲染和标签构造的职责委托给 `Template` 对象，保持了自身逻辑的简洁性。

## 6.2 Template 系统详解

### 6.2.1 对话模板机制

Template 系统是数据管道中最精巧的组件之一，位于 `src/llamafactory/data/template.py`。不同的语言模型对输入格式有不同的要求——LLaMA 2 使用 `[INST]...[/INST]` 标记，ChatGLM 使用 `[Round N]` 格式，Qwen 使用 `<|im_start|>...<|im_end|>` 标记。Template 系统将这些差异封装为统一接口。

```python
@dataclass
class Template:
    """对话模板的核心抽象"""
    format_user: Formatter       # 用户消息格式化器
    format_assistant: Formatter  # 助手消息格式化器
    format_system: Formatter     # 系统提示格式化器
    format_observation: Formatter  # 工具调用观察格式化器
    format_separator: Formatter  # 轮次分隔符
    default_system: str = ""     # 默认系统提示
    stop_words: List[str] = field(default_factory=list)
    efficient_eos: bool = False  # 是否使用高效 EOS 策略
```

每个 `Formatter` 负责将原始文本包装为特定模型要求的格式。这种组合模式使得新增模型模板只需定义一组 Formatter，而非修改任何处理逻辑。

### 6.2.2 模型模板注册

框架通过注册机制管理所有模板：

```python
# 注册 LLaMA 2 模板
_register_template(
    name="llama2",
    format_user=StringFormatter(slots=["[INST] {{content}} [/INST]"]),
    format_assistant=StringFormatter(slots=["{{content}} "]),
    format_system=StringFormatter(slots=["<<SYS>>\n{{content}}\n<</SYS>>\n\n"]),
)

# 注册 Qwen 模板
_register_template(
    name="qwen",
    format_user=StringFormatter(
        slots=["<|im_start|>user\n{{content}}<|im_end|>\n"]
    ),
    format_assistant=StringFormatter(
        slots=["<|im_start|>assistant\n{{content}}<|im_end|>\n"]
    ),
    format_system=StringFormatter(
        slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]
    ),
    stop_words=["<|im_end|>"],
    efficient_eos=True,
)
```

用户在训练时通过 `--template` 参数选择模板，框架自动匹配对应的格式化逻辑。

## 6.3 Tokenization 与标签掩码

### 6.3.1 Tokenization 流程

Template 的 `encode_multiturn()` 方法负责将格式化后的文本转换为 token 序列，同时生成对应的标签序列：

```python
def encode_multiturn(self, tokenizer, prompts, responses, system=None):
    """编码多轮对话，返回 input_ids 和 labels"""
    input_ids, labels = [], []

    # 编码系统提示（标签设为 IGNORE_INDEX）
    if system:
        system_ids = self._encode(tokenizer, self.format_system.apply(system))
        input_ids += system_ids
        labels += [IGNORE_INDEX] * len(system_ids)

    # 逐轮编码对话
    for prompt, response in zip(prompts, responses):
        # 用户输入部分：标签全部掩码
        user_ids = self._encode(tokenizer, self.format_user.apply(prompt))
        input_ids += user_ids
        labels += [IGNORE_INDEX] * len(user_ids)

        # 助手回复部分：标签保留真实 token id
        assistant_ids = self._encode(
            tokenizer, self.format_assistant.apply(response)
        )
        input_ids += assistant_ids
        labels += assistant_ids  # 只有这部分参与 loss 计算

    return input_ids, labels
```

### 6.3.2 标签掩码策略

标签掩码是监督微调的关键设计。其核心思想是：**只对模型应当生成的部分（assistant 回复）计算损失，用户输入和系统提示不参与梯度更新**。

这通过将非目标位置的 label 设为 `IGNORE_INDEX`（通常为 -100）实现，PyTorch 的 `CrossEntropyLoss` 会自动忽略这些位置。这一策略的好处在于：

- 模型不会因为"学习复述用户问题"而浪费容量
- 训练信号更集中、更高效
- 多轮对话中每一轮助手回复都贡献梯度，充分利用数据

### 6.3.3 多轮对话的拼接与截断

多轮对话被拼接为单一序列后，可能超出模型的上下文窗口。框架采用右截断策略——从序列末尾切断超长部分。这意味着较早的对话轮次会被优先保留。

```python
if len(input_ids) > cutoff_len:
    input_ids = input_ids[:cutoff_len]
    labels = labels[:cutoff_len]
```

对于超长多轮对话，一种替代方案是按轮次拆分为多条独立样本，但这会丢失上下文关联性。当前的截断策略在上下文保持和计算效率之间取得了平衡。

## 6.4 DataCollator 的实现

### 6.4.1 DataCollatorForSeq2Seq 的定制

DataCollator 负责将单条样本组装为训练批次。LLaMA-Factory 基于 HuggingFace 的 `DataCollatorForSeq2Seq` 进行定制，主要处理动态填充：

```python
@dataclass
class DataCollatorForSeq2Seq:
    """将变长序列填充为统一长度的批次"""
    tokenizer: PreTrainedTokenizer
    padding: str = "longest"       # 填充至批次内最长序列
    max_length: Optional[int] = None
    label_pad_token_id: int = IGNORE_INDEX  # 标签填充值

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        # 分离 labels（需要特殊填充值）
        labels = [f["labels"] for f in features] if "labels" in features[0] else None

        # 填充 input_ids 和 attention_mask
        batch = self.tokenizer.pad(
            features, padding=self.padding, max_length=self.max_length,
            return_tensors="pt",
        )
        # 填充 labels，使用 IGNORE_INDEX 而非 pad_token_id
        if labels is not None:
            max_len = max(len(l) for l in labels)
            batch["labels"] = torch.tensor([
                l + [self.label_pad_token_id] * (max_len - len(l))
                for l in labels
            ])
        return batch
```

这里的关键细节是 `label_pad_token_id` 的选择——使用 `IGNORE_INDEX`（-100）而非 tokenizer 的 `pad_token_id`，确保填充位置不会产生错误的损失信号。

### 6.4.2 动态填充的效率优势

相比将所有序列统一填充到 `max_length`，动态填充（`padding="longest"`）只填充到批次内最长序列的长度。在实际训练中，同一批次内序列长度的方差通常远小于 `max_length`，因此动态填充可以显著减少无效计算。

配合 `group_by_length=True` 参数使用时，Trainer 会将长度相近的样本分配到同一批次，进一步提升填充效率。这一组合策略可将训练吞吐量提升 20%-40%，是工程实践中不可忽视的优化手段。
