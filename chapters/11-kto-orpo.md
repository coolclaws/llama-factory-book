# 第11章 KTO 与 ORPO

## 11.1 超越配对偏好数据

DPO 及其变体要求训练数据以配对形式组织——每条数据包含同一 prompt 下的 chosen 和 rejected 两个响应。然而在实际场景中，获取这样的配对数据成本较高。KTO 和 ORPO 分别从不同角度解决了这一限制：KTO 仅需要 binary feedback（好或坏），而 ORPO 则将偏好优化直接融入到监督微调过程中。

## 11.2 KTO 原理与实现

### 11.2.1 KTO 的理论基础

KTO（Kahneman-Tversky Optimization）的设计灵感来源于行为经济学中的前景理论。该理论的核心观点是：人类对损失的敏感度高于对收益的敏感度。KTO 利用这一不对称性，对 desirable 和 undesirable 的样本施加不同权重的优化压力。

与 DPO 需要同一 prompt 下的配对比较不同，KTO 只需要知道某个响应是"好的"还是"坏的"，这大幅降低了数据标注的门槛。

### 11.2.2 KTO Loss 函数实现

KTO 的损失函数在代码中的实现体现了其独特的不对称设计：

```python
def kto_loss(
    self,
    policy_logps: torch.Tensor,
    reference_logps: torch.Tensor,
    labels: torch.Tensor,  # 1 表示 desirable, 0 表示 undesirable
    beta: float,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> torch.Tensor:
    # 计算隐式奖励
    logratios = policy_logps - reference_logps

    # 计算 KL 散度的期望作为基准
    kl = (policy_logps - reference_logps).mean().detach()

    # 分别处理 desirable 和 undesirable 样本
    desirable_mask = labels.bool()
    undesirable_mask = ~labels.bool()

    # desirable 样本：鼓励策略超越参考模型
    desirable_loss = -F.logsigmoid(beta * (logratios[desirable_mask] - kl))
    # undesirable 样本：惩罚策略偏离参考模型的方向
    undesirable_loss = -F.logsigmoid(beta * (kl - logratios[undesirable_mask]))

    loss = (
        desirable_weight * desirable_loss.mean()
        + undesirable_weight * undesirable_loss.mean()
    )
    return loss
```

这段代码的关键在于 `kl` 基准项的使用。对于 desirable 样本，损失函数鼓励 `logratios > kl`，即策略模型对好样本的偏好应超过平均水平。对于 undesirable 样本，损失函数要求 `logratios < kl`，即策略模型应对坏样本给予低于平均水平的概率。

### 11.2.3 Desirable/Undesirable 样本处理

KTO 的数据处理流程无需构造配对样本：

```python
class KTODataCollator:
    def __call__(self, features):
        input_ids = [f["input_ids"] for f in features]
        labels = [f["label"] for f in features]  # binary 标签
        kto_tags = torch.tensor([f["kto_tag"] for f in features])  # True/False

        batch = self.tokenizer.pad(
            {"input_ids": input_ids},
            return_tensors="pt"
        )
        batch["kto_tags"] = kto_tags
        return batch
```

在数据集构建阶段，每条样本只需附带一个 `kto_tag` 字段表示该响应是否符合期望。这使得利用用户的点赞/点踩等简单反馈信号成为可能。

## 11.3 ORPO 原理与实现

### 11.3.1 ORPO 的设计思想

ORPO（Odds Ratio Preference Optimization）提出了一种更为激进的简化方案：将偏好优化直接融入监督微调的损失函数中，彻底消除对参考模型的依赖。这意味着 ORPO 的训练过程只需要一个模型、一次前向传播就能同时完成 SFT 和偏好对齐。

### 11.3.2 Odds Ratio Loss 计算

ORPO 的核心是 odds ratio 损失，它衡量模型对 chosen 响应和 rejected 响应的"赔率比"：

```python
def orpo_loss(
    self,
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    # 计算 odds
    chosen_odds = policy_chosen_logps.exp() / (1 - policy_chosen_logps.exp())
    rejected_odds = policy_rejected_logps.exp() / (1 - policy_rejected_logps.exp())

    # 计算 log odds ratio
    log_odds_ratio = torch.log(chosen_odds / rejected_odds)

    # ORPO 损失 = SFT 损失 + beta * odds ratio 损失
    odds_ratio_loss = -F.logsigmoid(log_odds_ratio)

    # 与标准 SFT 损失结合
    sft_loss = -policy_chosen_logps.mean()
    total_loss = sft_loss + beta * odds_ratio_loss.mean()

    return total_loss
```

ORPO 损失由两部分组成：标准的 SFT 交叉熵损失确保模型学习 chosen 响应的内容，odds ratio 损失则推动模型拉大 chosen 和 rejected 之间的概率差距。`beta` 参数控制偏好优化项的权重。

### 11.3.3 无需参考模型的优势

ORPO 不依赖参考模型这一特性带来了显著的实践优势。首先，显存占用大幅降低，无需同时加载两份模型权重。其次，训练流程更加简单，不需要先完成 SFT 再进行偏好优化的两阶段训练。在代码层面，ORPO 的训练器实现也更为精简。

## 11.4 SimPO 与其他变体

### 11.4.1 SimPO 实现

SimPO（Simple Preference Optimization）进一步简化了偏好优化，使用序列的平均对数概率作为隐式奖励：

```python
def simpo_loss(self, policy_chosen_logps, policy_rejected_logps, beta, gamma):
    # 使用平均 log prob 作为奖励，加入长度归一化
    chosen_rewards = beta * policy_chosen_logps  # 已经是 average log prob
    rejected_rewards = beta * policy_rejected_logps

    logits = chosen_rewards - rejected_rewards - gamma  # gamma 为 margin 项
    loss = -F.logsigmoid(logits)
    return loss.mean()
```

SimPO 的独特之处在于引入了 `gamma` margin 参数，显式要求 chosen 和 rejected 之间保持一定的奖励差距。同时，SimPO 完全不需要参考模型，因为它直接使用策略模型自身的概率作为奖励信号。

## 11.5 统一接口设计

LLaMA-Factory 通过统一的接口设计，使得各种偏好优化方法可以无缝切换：

```python
# 在 finetuning_args 中通过 pref_loss 参数选择
if finetuning_args.pref_loss == "dpo":
    loss = self.dpo_loss(chosen_logps, rejected_logps, ref_chosen, ref_rejected, beta)
elif finetuning_args.pref_loss == "kto":
    loss = self.kto_loss(logps, ref_logps, labels, beta)
elif finetuning_args.pref_loss == "orpo":
    loss = self.orpo_loss(chosen_logps, rejected_logps, beta)
elif finetuning_args.pref_loss == "simpo":
    loss = self.simpo_loss(chosen_logps, rejected_logps, beta, gamma)
```

这种设计使得用户只需修改一个配置参数就能切换不同的偏好优化算法，极大地方便了实验对比。

## 11.6 方法对比与选择指南

各种偏好优化方法的选择取决于具体场景。当拥有高质量配对偏好数据时，DPO 是最稳定的选择。当只有 binary 反馈数据时，KTO 是唯一适用的方案。当希望简化训练流程、减少显存占用时，ORPO 或 SimPO 是理想之选，它们无需参考模型且可以一步完成 SFT 与对齐。在数据噪声较大的场景下，IPO 的均方误差损失比 DPO 的交叉熵损失更具鲁棒性。实践中建议从 DPO 开始尝试，根据数据特点和资源限制逐步调整方法选择。
