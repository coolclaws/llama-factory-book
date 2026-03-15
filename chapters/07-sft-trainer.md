# 第7章 SFT 训练器

## 7.1 监督微调入口分析

监督微调（Supervised Fine-Tuning, SFT）是将预训练语言模型适配到特定任务的核心环节。LLaMA-Factory 中 SFT 的完整流程由 `workflow.py` 中的 `run_sft()` 函数驱动。

### 7.1.1 run_sft() 入口函数

```python
def run_sft(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: Seq2SeqTrainingArguments,
    finetuning_args: FinetuningArguments,
    callbacks: Optional[List[TrainerCallback]] = None,
):
    """监督微调的顶层入口"""
    # 1. 加载 tokenizer
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]

    # 2. 加载并预处理数据集
    dataset = get_dataset(
        model_args, data_args, training_args, stage="sft",
        **tokenizer_module,
    )

    # 3. 加载模型（可能包含 LoRA/QLoRA 适配器）
    model = load_model(
        tokenizer, model_args, finetuning_args,
        training_args.do_train,
    )

    # 4. 构造 DataCollator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        label_pad_token_id=IGNORE_INDEX,
    )

    # 5. 初始化自定义 Trainer 并启动训练
    trainer = CustomSeq2SeqTrainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=dataset.get("train_dataset"),
        eval_dataset=dataset.get("eval_dataset"),
        callbacks=callbacks,
        compute_metrics=compute_metrics if training_args.predict_with_generate else None,
    )

    if training_args.do_train:
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        trainer.save_state()
```

这个函数遵循了清晰的阶段划分：资源准备 → 数据加载 → 模型构建 → 训练执行。每个阶段的具体实现都封装在独立模块中，`run_sft()` 本身只负责编排。

## 7.2 CustomSeq2SeqTrainer 设计

### 7.2.1 继承体系

`CustomSeq2SeqTrainer` 继承自 HuggingFace Transformers 的 `Seq2SeqTrainer`，后者又继承自 `Trainer`。这种继承链使得框架能复用 Transformers 生态中成熟的训练基础设施，同时通过方法覆盖注入定制逻辑。

```python
class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    """扩展 Seq2SeqTrainer，添加 LLaMA-Factory 特有的功能"""

    def __init__(self, finetuning_args=None, **kwargs):
        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """自定义损失计算，支持额外的正则化项"""
        return super().compute_loss(model, inputs, return_outputs, **kwargs)

    def save_model(self, output_dir=None, _internal_call=False):
        """覆盖保存逻辑，处理 LoRA 适配器的单独保存"""
        if self.finetuning_args.finetuning_type == "lora":
            self.model.save_pretrained(output_dir)
        else:
            super().save_model(output_dir, _internal_call)

    def prediction_step(self, model, inputs, prediction_loss_only, **kwargs):
        """自定义预测步骤，支持生成式评估"""
        # 在评估阶段使用 generate() 而非 forward()
        ...
```

其中 `save_model()` 的覆盖尤为重要——在 LoRA 微调时，只需保存适配器权重（通常几十 MB），而非完整模型参数（数十 GB），极大节省了存储开销。

## 7.3 训练参数与优化策略

### 7.3.1 Loss 计算逻辑

SFT 使用标准的交叉熵损失函数，但通过标签掩码机制只在 assistant 回复位置计算：

```python
# 交叉熵损失计算（HuggingFace Transformers 内部实现）
loss_fct = CrossEntropyLoss(ignore_index=IGNORE_INDEX)
# shift 操作：将 labels 右移一位，实现自回归预测
shift_logits = logits[..., :-1, :].contiguous()
shift_labels = labels[..., 1:].contiguous()
loss = loss_fct(
    shift_logits.view(-1, shift_logits.size(-1)),
    shift_labels.view(-1),
)
```

自回归语言模型的 loss 计算有一个容易忽略的细节：logits 和 labels 之间存在一位偏移。位置 `t` 的 logit 预测的是位置 `t+1` 的 token，因此需要 shift 操作对齐。

### 7.3.2 梯度累积与混合精度训练

梯度累积允许在显存有限的情况下模拟更大的有效批次大小：

```python
# 训练参数配置示例
training_args = Seq2SeqTrainingArguments(
    per_device_train_batch_size=4,       # 每卡实际批次
    gradient_accumulation_steps=8,       # 梯度累积步数
    # 有效批次 = 4 × 8 = 32
    fp16=True,                           # 使用 FP16 混合精度
    bf16=False,                          # 或使用 BF16（A100/H100 推荐）
)
```

混合精度训练通过在前向传播中使用半精度（FP16/BF16）浮点数减少显存占用和计算量，同时在梯度更新时保持 FP32 精度以保证数值稳定性。BF16 格式在 Ampere 及以上架构的 GPU 上表现更优，其动态范围与 FP32 相同，避免了 FP16 常见的溢出问题。

### 7.3.3 学习率调度器

框架支持多种学习率调度策略，通过 `lr_scheduler_type` 参数选择：

```python
# 常用调度器选择
lr_scheduler_type = "cosine"      # 余弦退火，最常用
lr_scheduler_type = "linear"      # 线性衰减
lr_scheduler_type = "constant"    # 恒定学习率
lr_scheduler_type = "cosine_with_restarts"  # 带重启的余弦退火
```

余弦退火（cosine）是大模型微调中最广泛使用的调度策略。它在训练初期维持较高的学习率进行充分探索，后期平滑降低学习率精细收敛。通常配合 warmup 使用，前 3%-10% 的步数线性升温至目标学习率。

## 7.4 Checkpoint 与评估

### 7.4.1 Checkpoint 保存策略

Trainer 支持按步数或按 epoch 保存检查点：

```python
training_args = Seq2SeqTrainingArguments(
    save_strategy="steps",        # 按步数保存
    save_steps=500,               # 每 500 步保存一次
    save_total_limit=3,           # 最多保留 3 个检查点
    load_best_model_at_end=True,  # 训练结束后加载最优模型
    metric_for_best_model="eval_loss",  # 以验证损失为筛选指标
)
```

`save_total_limit` 机制自动清理旧检查点，避免磁盘空间耗尽。当设置 `load_best_model_at_end=True` 时，训练结束后会自动加载验证指标最优的检查点，而非最后一步的权重。

### 7.4.2 评估指标集成

当启用 `predict_with_generate=True` 时，评估阶段会使用模型的 `generate()` 方法生成文本，然后计算 BLEU 和 ROUGE 等生成质量指标：

```python
def compute_metrics(eval_preds):
    """计算生成式评估指标"""
    preds, labels = eval_preds
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # 计算 ROUGE 分数
    result = rouge_scorer.compute(
        predictions=decoded_preds,
        references=decoded_labels,
    )
    # 计算 BLEU 分数
    result["bleu"] = bleu_metric.compute(
        predictions=decoded_preds,
        references=decoded_labels,
    )["bleu"]
    return result
```

### 7.4.3 训练日志与监控

Trainer 原生支持 TensorBoard 和 Weights & Biases 日志系统：

```python
training_args = Seq2SeqTrainingArguments(
    logging_steps=10,             # 每 10 步记录一次
    logging_dir="./logs",         # TensorBoard 日志目录
    report_to=["tensorboard", "wandb"],  # 同时输出到两个平台
)
```

日志中记录的关键指标包括 `train_loss`、`learning_rate`、`eval_loss`、`grad_norm` 等。其中 `grad_norm` 可用于监控训练稳定性——若梯度范数持续增大，往往是学习率过高或数据异常的信号。

### 7.4.4 Early Stopping

通过 `EarlyStoppingCallback` 实现训练早停：

```python
from transformers import EarlyStoppingCallback

trainer = CustomSeq2SeqTrainer(
    ...,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=3,     # 容忍 3 次评估无改善
            early_stopping_threshold=0.01, # 改善阈值
        )
    ],
)
```

早停机制在验证指标连续 `patience` 次评估未改善时终止训练，有效防止过拟合。这在小数据集微调场景下尤其重要，因为模型容量远大于数据量，过拟合风险很高。
