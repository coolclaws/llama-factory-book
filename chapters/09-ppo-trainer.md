# 第9章 PPO 训练器

## 9.1 PPO 算法概述

PPO（Proximal Policy Optimization）是 RLHF 流程中最经典的强化学习算法之一。在大语言模型对齐场景中，PPO 通过奖励模型的反馈信号来优化策略模型的生成行为。LLaMA-Factory 基于 trl 库的 PPOTrainer 进行了深度定制，提供了完整的 PPO 训练管线。

整个 PPO 训练流程可以概括为四个核心步骤：生成响应、奖励打分、优势估计和策略更新。这一闭环迭代构成了 RLHF 的核心循环。

## 9.2 run_ppo() 工作流

`run_ppo()` 是 PPO 训练的入口函数，定义在 `src/llamafactory/train/ppo/workflow.py` 中。该函数负责初始化所有必要组件并启动训练循环。

```python
def run_ppo(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[List["TrainerCallback"]] = None,
):
    model, tokenizer = load_model_and_tokenizer(model_args, finetuning_args, ...)
    dataset = get_dataset(model_args, data_args, tokenizer, ...)
    reward_model = load_reward_model(model_args, finetuning_args)

    trainer = CustomPPOTrainer(
        model_args=model_args,
        training_args=training_args,
        finetuning_args=finetuning_args,
        model=model,
        reward_model=reward_model,
        tokenizer=tokenizer,
        dataset=dataset,
    )
    trainer.ppo_train()
```

工作流首先加载策略模型和分词器，然后加载数据集与奖励模型。值得注意的是，PPO 需要同时维护策略模型和奖励模型两套参数，这对显存管理提出了较高要求。

## 9.3 CustomPPOTrainer 的设计

`CustomPPOTrainer` 继承自 trl 库的 `PPOTrainer`，在其基础上增加了与 LLaMA-Factory 生态的集成逻辑。

```python
class CustomPPOTrainer(PPOTrainer):
    def __init__(self, model_args, training_args, finetuning_args,
                 model, reward_model, tokenizer, dataset, **kwargs):
        # 初始化 PPO 配置
        ppo_config = PPOConfig(
            model_name=model_args.model_name_or_path,
            learning_rate=training_args.learning_rate,
            mini_batch_size=training_args.per_device_train_batch_size,
            batch_size=training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps,
            ppo_epochs=finetuning_args.ppo_epochs,
            cliprange=finetuning_args.ppo_clip_ratio,
        )
        super().__init__(config=ppo_config, model=model, tokenizer=tokenizer, ...)
        self.reward_model = reward_model
```

该类的设计要点在于将 LLaMA-Factory 的参数体系映射到 trl 的 PPOConfig 中，同时管理奖励模型的生命周期。

## 9.4 PPO 核心训练循环

### 9.4.1 生成响应

每一轮迭代首先使用当前策略模型对输入 prompt 进行采样生成：

```python
def generate_responses(self, queries):
    generation_kwargs = {
        "top_k": 0,
        "top_p": 1.0,
        "do_sample": True,
        "max_new_tokens": self.generating_args.max_new_tokens,
        "temperature": self.generating_args.temperature,
        "pad_token_id": self.tokenizer.pad_token_id,
    }
    responses = self.model.generate(queries, **generation_kwargs)
    return responses
```

生成阶段使用采样策略而非贪心解码，这保证了策略的探索性。温度参数控制生成的多样性，在 PPO 训练中通常设置为 0.7 至 1.0 之间。

### 9.4.2 奖励打分

生成的响应被送入奖励模型进行评分：

```python
def compute_rewards(self, queries, responses):
    texts = [q + r for q, r in zip(queries, responses)]
    rewards = self.reward_model(texts)
    # 应用 KL 惩罚
    kl_penalty = self.compute_kl_penalty(queries, responses)
    adjusted_rewards = [r - self.kl_coef * kl for r, kl in zip(rewards, kl_penalty)]
    return adjusted_rewards
```

奖励信号中叠加了 KL 散度惩罚项，防止策略模型偏离参考模型过远。

### 9.4.3 优势估计（GAE）

LLaMA-Factory 采用 GAE（Generalized Advantage Estimation）来计算优势函数，平衡偏差与方差：

```python
def compute_gae(self, rewards, values, gamma=1.0, lam=0.95):
    advantages = []
    last_gae = 0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        last_gae = delta + gamma * lam * last_gae
        advantages.insert(0, last_gae)
    return advantages
```

GAE 中的 `lam` 参数控制偏差-方差的权衡。当 `lam=1` 时退化为蒙特卡洛估计，当 `lam=0` 时退化为单步 TD 估计。

### 9.4.4 策略更新与 PPO Clip

策略更新阶段使用 PPO 的截断目标函数：

```python
def compute_ppo_loss(self, old_logprobs, new_logprobs, advantages, clip_ratio=0.2):
    ratio = torch.exp(new_logprobs - old_logprobs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
    loss = -torch.min(surr1, surr2).mean()
    return loss
```

`clip_ratio` 默认为 0.2，限制了每次更新的策略变化幅度。这一机制是 PPO 稳定性的关键保证——即使优势估计不准确，截断操作也能防止灾难性的策略偏移。

## 9.5 KL 散度惩罚与参考模型

KL 散度惩罚是 RLHF 中约束策略模型不偏离原始模型的核心机制。LLaMA-Factory 支持多种 KL 惩罚计算方式：

```python
def compute_kl_penalty(self, logprobs, ref_logprobs, kl_penalty_type="kl"):
    if kl_penalty_type == "kl":
        return logprobs - ref_logprobs
    elif kl_penalty_type == "abs":
        return torch.abs(logprobs - ref_logprobs)
    elif kl_penalty_type == "mse":
        return 0.5 * (logprobs - ref_logprobs) ** 2
```

参考模型在整个训练过程中保持冻结状态。当使用 LoRA 微调时，参考模型可以通过禁用 adapter 来高效获取，避免额外的显存占用。这一优化在 `create_ref_model()` 中实现，通过共享基座模型的权重来节省资源。

## 9.6 Mini-batch 更新与经验回放

PPO 在每次收集完一批经验后，会进行多轮的 mini-batch 更新：

```python
for epoch in range(ppo_epochs):
    for mini_batch in create_mini_batches(experience_buffer, mini_batch_size):
        loss = compute_ppo_loss(
            mini_batch.old_logprobs,
            model(mini_batch.states),
            mini_batch.advantages
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

经验回放缓冲区存储了每一步的状态、动作、奖励、旧策略的对数概率以及价值估计。`ppo_epochs` 参数控制每批数据的重复使用次数，通常设置为 2 至 4 之间。过多的重复更新会导致策略偏离采集时的行为策略过远，从而引发训练不稳定。

## 9.7 Reward Shaping 技术

LLaMA-Factory 支持多种 reward shaping 策略来改善 PPO 训练的信号质量。包括奖励归一化（将奖励标准化到均值为零、方差为一）、奖励裁剪（防止极端奖励值导致梯度爆炸）以及基于长度的奖励惩罚（避免模型学习到通过生成冗长文本来获取高分的投机策略）。这些技术共同提升了训练过程的稳定性与最终模型的生成质量。
