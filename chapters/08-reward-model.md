# 第8章 奖励模型

## 8.1 奖励模型在 RLHF 中的位置

在 RLHF（基于人类反馈的强化学习）管线中，奖励模型（Reward Model, RM）扮演着"人类偏好代理"的角色。完整的 RLHF 流程包含三个阶段：SFT 预训练 → 奖励模型训练 → PPO 强化学习。奖励模型的训练是承上启下的关键环节——它将人类标注员的主观偏好判断提炼为一个可微分的标量信号，供后续 PPO 阶段使用。

LLaMA-Factory 中奖励模型训练的入口为 `run_rm()` 函数，整体架构与 SFT 保持一致的编排模式，但在数据处理、模型结构和损失函数上有本质区别。

## 8.2 run_rm() 训练流程

### 8.2.1 入口函数结构

```python
def run_rm(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: TrainingArguments,
    finetuning_args: FinetuningArguments,
    callbacks: Optional[List[TrainerCallback]] = None,
):
    """奖励模型训练入口"""
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]

    # 加载偏好数据集（包含 chosen/rejected 对）
    dataset = get_dataset(
        model_args, data_args, training_args, stage="rm",
        **tokenizer_module,
    )

    # 加载带 value head 的模型
    model = load_model(
        tokenizer, model_args, finetuning_args,
        training_args.do_train,
        add_valuehead=True,  # 关键：添加奖励值输出头
    )

    # 使用专用的 PairwiseDataCollator
    data_collator = PairwiseDataCollator(
        tokenizer=tokenizer,
        label_pad_token_id=IGNORE_INDEX,
    )

    trainer = PairwiseTrainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset.get("train_dataset"),
        eval_dataset=dataset.get("eval_dataset"),
        compute_metrics=compute_accuracy,
        **tokenizer_module,
    )

    trainer.train()
```

与 SFT 流程相比，有三个显著差异：模型加载时设置 `add_valuehead=True`、使用 `PairwiseDataCollator` 处理偏好对、以及训练器切换为 `PairwiseTrainer`。

## 8.3 PairwiseDataCollator 实现

### 8.3.1 构造 Chosen/Rejected 对

偏好数据的核心结构是成对出现的回复——一个被人类标注员选为更优（chosen），另一个被认为较差（rejected）。`PairwiseDataCollator` 的职责是将这些配对数据组装为模型可消费的批次。

```python
@dataclass
class PairwiseDataCollator(DataCollatorForSeq2Seq):
    """将偏好对数据组装为训练批次"""

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        # 每条样本包含 chosen 和 rejected 两个序列
        # 将它们拆分为独立的样本
        concatenated_features = []
        for feature in features:
            # chosen 样本
            concatenated_features.append({
                "input_ids": feature["chosen_input_ids"],
                "attention_mask": feature["chosen_attention_mask"],
            })
            # rejected 样本
            concatenated_features.append({
                "input_ids": feature["rejected_input_ids"],
                "attention_mask": feature["rejected_attention_mask"],
            })

        # 使用父类的填充逻辑统一处理
        batch = super().__call__(concatenated_features)
        return batch
```

这种设计将 chosen 和 rejected 交错排列在同一批次中。在后续的 loss 计算中，通过索引的奇偶性即可区分两类样本——偶数索引为 chosen，奇数索引为 rejected。这比维护两个独立批次更高效，避免了额外的内存分配和同步开销。

## 8.4 奖励模型架构

### 8.4.1 Value Head 设计

奖励模型在因果语言模型（CausalLM）的基础上添加一个线性投影头（value head），将隐藏状态映射为标量奖励分数：

```python
class AutoModelForCausalLMWithValueHead(PreTrainedModel):
    """在 CausalLM 基础上添加 value head 的包装模型"""

    def __init__(self, pretrained_model, **kwargs):
        super().__init__(pretrained_model.config)
        self.pretrained_model = pretrained_model
        # Value head：将隐藏维度映射到标量
        self.v_head = nn.Linear(
            pretrained_model.config.hidden_size, 1, bias=False
        )

    def forward(self, input_ids, attention_mask=None, **kwargs):
        # 获取基础模型的隐藏状态
        outputs = self.pretrained_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs,
        )
        # 取最后一层隐藏状态
        hidden_states = outputs.hidden_states[-1]
        # 通过 value head 获得奖励分数
        rewards = self.v_head(hidden_states).squeeze(-1)

        # 取序列最后一个有效 token 的奖励作为整体奖励
        # （即 EOS token 位置的奖励值）
        batch_size = input_ids.shape[0]
        seq_lengths = attention_mask.sum(dim=-1) - 1
        reward_scores = rewards[
            torch.arange(batch_size), seq_lengths
        ]
        return reward_scores, outputs
```

取最后一个有效 token 位置的奖励值是一个重要的设计选择。这个位置汇聚了整个序列的语义信息（因果注意力机制保证了信息从左到右的积累），因此能对整条回复的质量给出全局评判。

## 8.5 损失函数与训练

### 8.5.1 Pairwise Ranking Loss

奖励模型的训练目标是：让 chosen 回复获得比 rejected 回复更高的奖励分数。这通过 pairwise ranking loss 实现：

```python
def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
    """计算奖励模型的 pairwise ranking loss"""
    # 前向传播获取所有样本的奖励分数
    rewards, outputs = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
    )

    # 拆分 chosen 和 rejected 的分数
    # 批次中交错排列：[chosen_0, rejected_0, chosen_1, rejected_1, ...]
    batch_size = rewards.size(0) // 2
    chosen_rewards = rewards[::2]    # 偶数索引
    rejected_rewards = rewards[1::2]  # 奇数索引

    # Bradley-Terry 模型的负对数似然
    loss = -torch.nn.functional.logsigmoid(
        chosen_rewards - rejected_rewards
    ).mean()

    return (loss, outputs) if return_outputs else loss
```

这个 loss 函数基于 Bradley-Terry 模型。`logsigmoid(r_chosen - r_rejected)` 的含义是：当 chosen 的奖励远高于 rejected 时，loss 趋近于 0；当两者接近或反转时，loss 迅速增大。这种形式比简单的 margin loss（如 `max(0, margin - (r_c - r_r))`）更平滑，梯度信号更稳定。

### 8.5.2 奖励分数的归一化

在实际训练中，奖励分数的尺度可能漂移。为保证训练稳定性，框架支持对奖励分数进行归一化处理：

```python
# 在训练过程中维护奖励分数的运行统计量
reward_mean = rewards.mean()
reward_std = rewards.std()
normalized_rewards = (rewards - reward_mean) / (reward_std + 1e-8)
```

归一化防止奖励分数的绝对值过大或过小，保证 sigmoid 函数工作在有效区间内。若分数差异过大，sigmoid 饱和导致梯度消失；过小则训练信号微弱。

## 8.6 评估与下游集成

### 8.6.1 评估指标

奖励模型的核心评估指标是**配对准确率**——模型是否正确判断了 chosen 优于 rejected：

```python
def compute_accuracy(eval_preds):
    """计算奖励模型的配对判断准确率"""
    preds, _ = eval_preds
    preds = preds.reshape(-1, 2)  # [num_pairs, 2]
    # 检查 chosen 分数是否高于 rejected
    accuracy = (preds[:, 0] > preds[:, 1]).astype(float).mean()
    return {"accuracy": accuracy}
```

一个良好的奖励模型应达到 70% 以上的配对准确率。低于这个阈值通常意味着数据质量不足或模型容量不够，此时进行 PPO 训练可能产生奖励 hacking 现象——模型学会利用奖励模型的漏洞而非真正提升质量。

### 8.6.2 与 PPO 训练的衔接

训练完成的奖励模型将在 PPO 阶段作为环境反馈信号的来源。PPO 训练器（`run_ppo()`）加载冻结的奖励模型，对策略模型生成的每条回复进行打分：

```python
# PPO 训练中使用奖励模型的简化流程
with torch.no_grad():
    reward_scores, _ = reward_model(
        input_ids=generated_ids,
        attention_mask=generated_mask,
    )
# reward_scores 被传递给 PPO 算法作为优化信号
advantages = compute_gae(reward_scores, values, ...)
```

奖励模型在 PPO 阶段始终保持冻结状态，不参与梯度更新。这种分离确保了奖励信号的稳定性——如果奖励模型与策略模型同步更新，容易陷入"奖励模型追逐策略"的不稳定循环。这一设计决策体现了 RLHF 管线中各组件职责分离的原则。
