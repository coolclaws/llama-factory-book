# 第10章 DPO 训练器

## 10.1 DPO 算法原理

DPO（Direct Preference Optimization）是一种简洁而高效的偏好优化算法。与 PPO 需要先训练奖励模型再进行强化学习的两阶段流程不同，DPO 将偏好学习问题直接转化为一个分类问题，从人类偏好数据中直接优化策略模型。这一简化不仅降低了训练复杂度，也消除了奖励模型引入的额外误差。

DPO 的核心洞察在于：最优策略可以通过参考模型和偏好数据的对数概率比值直接表达，无需显式地学习一个奖励函数。

## 10.2 run_dpo() 工作流

DPO 训练的入口函数 `run_dpo()` 位于 `src/llamafactory/train/dpo/workflow.py`：

```python
def run_dpo(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    callbacks: Optional[List["TrainerCallback"]] = None,
):
    model, tokenizer = load_model_and_tokenizer(model_args, finetuning_args, ...)
    dataset = get_dataset(model_args, data_args, tokenizer, ...)
    data_collator = PairwiseDataCollatorWithPadding(tokenizer=tokenizer)

    # 创建参考模型
    ref_model = create_ref_model(model_args, finetuning_args)

    trainer = CustomDPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=dataset,
        finetuning_args=finetuning_args,
    )
    trainer.train()
```

与 PPO 工作流的显著区别在于：DPO 不需要加载奖励模型，取而代之的是一个冻结的参考模型用于计算基准概率。数据层使用 `PairwiseDataCollatorWithPadding` 来处理成对的 chosen/rejected 样本。

## 10.3 DPO Loss 的代码实现

DPO 的损失函数是整个算法的核心，其数学表达式为：

$$L_{DPO} = -\log\sigma(\beta \cdot (log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}))$$

对应的代码实现如下：

```python
def dpo_loss(
    self,
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps)
    logits = chosen_rewards - rejected_rewards

    if label_smoothing > 0:
        loss = (
            -label_smoothing * F.logsigmoid(-logits)
            - (1 - label_smoothing) * F.logsigmoid(logits)
        )
    else:
        loss = -F.logsigmoid(logits)

    return loss.mean()
```

`beta` 参数控制偏好优化的强度。较大的 beta 值使模型更加严格地遵循偏好数据的排序，较小的 beta 值则使模型更加保守，倾向于停留在参考模型附近。实践中 beta 通常设置为 0.1 至 0.5 之间。

## 10.4 参考模型 Log Probabilities 的计算

参考模型的对数概率计算是 DPO 训练中的关键步骤：

```python
def compute_reference_log_probs(self, batch):
    """计算参考模型在 chosen 和 rejected 样本上的 log probabilities"""
    if self.ref_model is not None:
        with torch.no_grad():
            ref_outputs_chosen = self.ref_model(
                input_ids=batch["chosen_input_ids"],
                attention_mask=batch["chosen_attention_mask"],
            )
            ref_outputs_rejected = self.ref_model(
                input_ids=batch["rejected_input_ids"],
                attention_mask=batch["rejected_attention_mask"],
            )
    else:
        # 使用 LoRA 的情况：禁用 adapter 得到参考模型输出
        with self.model.disable_adapter():
            ref_outputs_chosen = self.model(...)
            ref_outputs_rejected = self.model(...)

    ref_chosen_logps = self._get_batch_logps(ref_outputs_chosen, batch["chosen_labels"])
    ref_rejected_logps = self._get_batch_logps(ref_outputs_rejected, batch["rejected_labels"])
    return ref_chosen_logps, ref_rejected_logps
```

当使用 LoRA 微调时，参考模型可以通过 `disable_adapter()` 上下文管理器高效实现，无需在显存中维护两份完整模型权重。这是 LLaMA-Factory 中的重要优化策略。

### 10.4.1 序列级对数概率

`_get_batch_logps()` 将 token 级别的对数概率聚合为序列级别的分数：

```python
def _get_batch_logps(self, logits, labels, average_log_prob=False):
    per_token_logps = torch.gather(
        logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)
    ).squeeze(2)
    # 仅计算非填充位置的对数概率
    loss_mask = (labels != self.label_pad_token_id)
    per_token_logps = per_token_logps * loss_mask

    if average_log_prob:
        return per_token_logps.sum(-1) / loss_mask.sum(-1)
    return per_token_logps.sum(-1)
```

是否使用平均对数概率（`average_log_prob`）对训练结果有显著影响。使用求和方式会导致模型倾向于生成较短的序列，而平均方式则消除了长度偏差。

## 10.5 Chosen/Rejected 样本处理

DPO 数据的处理流程将每条偏好数据拆分为 chosen 和 rejected 两部分：

```python
class PairwiseDataCollatorWithPadding:
    def __call__(self, features):
        # 将 chosen 和 rejected 分别拼接和填充
        chosen_features = [{"input_ids": f["chosen_input_ids"], ...} for f in features]
        rejected_features = [{"input_ids": f["rejected_input_ids"], ...} for f in features]

        chosen_batch = self.tokenizer.pad(chosen_features, return_tensors="pt")
        rejected_batch = self.tokenizer.pad(rejected_features, return_tensors="pt")

        batch = {
            "chosen_input_ids": chosen_batch["input_ids"],
            "rejected_input_ids": rejected_batch["input_ids"],
            # ... 其他字段
        }
        return batch
```

数据预处理阶段确保 chosen 和 rejected 样本共享相同的 prompt 前缀，仅在响应部分有所不同。这一点对于 DPO 的正确性至关重要。

## 10.6 CustomDPOTrainer 的扩展设计

`CustomDPOTrainer` 在 trl 的 `DPOTrainer` 基础上进行了多项扩展：

```python
class CustomDPOTrainer(DPOTrainer):
    def __init__(self, finetuning_args, **kwargs):
        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args
        self.beta = finetuning_args.dpo_beta
        self.loss_type = finetuning_args.dpo_loss_type  # "sigmoid", "ipo", "cdpo"
        self.label_smoothing = finetuning_args.dpo_label_smoothing
```

该类的核心扩展点包括：支持多种 DPO 变体的损失类型切换、自定义日志记录以及与 LLaMA-Factory 训练生态的深度集成。

## 10.7 DPO 变体支持

### 10.7.1 IPO（Identity Preference Optimization）

IPO 使用均方误差替代交叉熵，避免了过度拟合偏好数据的风险：

```python
if self.loss_type == "ipo":
    loss = (logits - 1 / (2 * self.beta)) ** 2
```

### 10.7.2 cDPO（Conservative DPO）

cDPO 通过引入标签噪声来增强鲁棒性，其实现本质上就是带有 label smoothing 的标准 DPO。当 `label_smoothing > 0` 时，损失函数自动切换到 cDPO 模式，在保持偏好方向的同时容忍标注中一定比例的噪声。

## 10.8 训练稳定性技巧

DPO 训练中常见的不稳定问题及应对策略包括：梯度裁剪防止 logits 差值过大导致的数值溢出；选择合理的 beta 值（过大导致训练不稳定，过小则优化信号不足）；使用余弦学习率调度器配合适当的预热步数；以及监控 chosen 和 rejected 的奖励差距（reward margin），确保模型确实在学习区分优劣响应。当 reward margin 持续缩小时，通常意味着训练出现了退化。
