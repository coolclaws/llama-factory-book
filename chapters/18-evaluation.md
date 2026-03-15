# 第18章 模型评估

## 18.1 评估模块架构概述

LLaMA-Factory 的评估模块位于 `src/llamafactory/eval/` 目录下，主要包含 `evaluator.py`（核心评估逻辑）和 `template.py`（评估模板定义）。整个评估系统围绕选择题范式设计，支持 MMLU、C-Eval、CMMLU 等主流基准测试。

评估入口函数 `run_eval()` 的调用链如下：

```python
def run_eval():
    model_args, data_args, eval_args, finetuning_args = get_eval_args()
    evaluator = Evaluator(model_args, data_args, eval_args, finetuning_args)
    evaluator.eval()
```

`Evaluator` 类封装了从模型加载到结果保存的完整评估流程。初始化时加载模型和 tokenizer，`eval()` 方法遍历所有指定的评估任务，逐一计算指标。

## 18.2 run_eval() 工作流

`Evaluator.eval()` 方法是评估的核心驱动循环。其工作流程分为四个阶段：任务发现、数据加载、模型推理、指标计算。

```python
class Evaluator:
    def __init__(self, model_args, data_args, eval_args, finetuning_args):
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_args, finetuning_args
        )
        self.eval_args = eval_args
        self.template = get_eval_template(eval_args.lang)

    def eval(self):
        results = {}
        task_list = self._load_task_list(self.eval_args.task)

        for task_name, task_data in task_list.items():
            accuracy = self._eval_single_task(task_name, task_data)
            results[task_name] = accuracy

        self._save_results(results)
        self._print_summary(results)
```

任务列表通过 `task` 参数指定（如 `mmlu_test`、`ceval_validation`），系统根据任务名自动定位对应的数据文件。每个任务独立评估后汇总结果。

## 18.3 基准评估支持

### 18.3.1 MMLU（Massive Multitask Language Understanding）

MMLU 涵盖 57 个学科的选择题，从人文到 STEM 全面覆盖。LLaMA-Factory 内置了完整的 MMLU 数据集映射，按学科分类存储：

```python
MMLU_SUBJECTS = {
    "abstract_algebra": "stem",
    "anatomy": "stem",
    "astronomy": "stem",
    "business_ethics": "other",
    "clinical_knowledge": "stem",
    # ... 共 57 个学科
}
```

### 18.3.2 C-Eval 与 CMMLU

C-Eval 和 CMMLU 是中文能力评估基准。C-Eval 涵盖 52 个学科，分为四个难度级别。评估模板针对中文场景进行了适配，提示语使用中文构建，确保评估的准确性。

```python
# 中文评估模板
class EvalTemplate:
    def __init__(self, lang: str):
        if lang == "zh":
            self.prefix = "以下是关于{subject}的单项选择题，请直接给出正确答案的选项。"
            self.connector = "\n"
        elif lang == "en":
            self.prefix = "The following are multiple choice questions about {subject}."
            self.connector = "\n"
```

## 18.4 评估数据加载与格式化

评估数据的加载流程遵循统一的格式规范。每条评估样本包含题干（question）、选项（choices）和正确答案（answer）。数据从 CSV 文件加载后，通过模板格式化为模型可理解的 prompt：

```python
def _format_example(self, example, subject, include_answer=True):
    prompt = self.template.prefix.format(subject=subject)
    prompt += self.template.connector

    prompt += example["question"] + "\n"
    for i, choice in enumerate(["A", "B", "C", "D"]):
        prompt += f"{choice}. {example[choice]}\n"

    prompt += "答案："
    if include_answer:
        prompt += example["answer"] + "\n\n"

    return prompt
```

格式化后的 prompt 将题目信息和选项清晰地呈现给模型，末尾的"答案："提示模型输出选项字母。

## 18.5 Few-shot 评估的实现

Few-shot 评估是基准测试中的标准做法，通过在 prompt 前添加若干已解答的示例帮助模型理解任务格式。LLaMA-Factory 通过 `n_shot` 参数控制示例数量：

```python
def _build_prompt(self, task_data, subject, example, n_shot=5):
    dev_data = task_data["dev"]  # 开发集用作 few-shot 示例
    prompt = ""

    # 添加 few-shot 示例
    for i in range(min(n_shot, len(dev_data))):
        prompt += self._format_example(dev_data[i], subject, include_answer=True)

    # 添加待评估的题目（不含答案）
    prompt += self._format_example(example, subject, include_answer=False)

    return prompt
```

开发集（dev split）中的样本被用作 few-shot 示例，每个示例都包含完整的题目和正确答案。模型通过这些示例学习回答格式，然后对测试题目给出预测。MMLU 标准评估使用 5-shot，C-Eval 通常使用 5-shot 或 0-shot。

## 18.6 生成式评估 vs 判别式评估

LLaMA-Factory 的基准评估主要采用判别式方法，即比较模型对各选项 token 的对数概率，选择概率最高的选项作为预测答案：

```python
def _eval_single_task(self, task_name, task_data):
    correct = 0
    total = 0

    for example in task_data["test"]:
        prompt = self._build_prompt(task_data, task_name, example)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits

        # 取最后一个 token 位置的 logits
        last_logits = logits[0, -1, :]

        # 比较 A/B/C/D 四个选项 token 的概率
        choice_ids = [self.tokenizer.encode(c, add_special_tokens=False)[0]
                      for c in ["A", "B", "C", "D"]]
        choice_logits = last_logits[choice_ids]
        pred = ["A", "B", "C", "D"][choice_logits.argmax().item()]

        if pred == example["answer"]:
            correct += 1
        total += 1

    return correct / total
```

这种方法的优势在于只需要一次前向传播即可得到预测，而无需等待自回归生成，效率显著高于生成式评估。生成式评估则适用于开放式任务（如翻译和摘要），通过计算 BLEU、ROUGE 等指标衡量生成质量。

## 18.7 批量评估的优化策略

为提高评估效率，LLaMA-Factory 支持批量推理。多条评估样本被组装成一个 batch 同时送入模型：

```python
def _batch_eval(self, examples, batch_size=8):
    predictions = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        prompts = [ex["prompt"] for ex in batch]

        # 左填充以对齐 batch 中不同长度的序列
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True
        ).to(self.model.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits

        # 提取每个样本最后一个非填充 token 的 logits
        for j, length in enumerate(inputs.attention_mask.sum(dim=1)):
            last_logit = logits[j, length - 1, :]
            predictions.append(self._get_prediction(last_logit))

    return predictions
```

关键细节在于使用左填充（left padding）策略，确保所有序列的最后一个有效 token 对齐在序列末尾。`per_device_eval_batch_size` 参数控制 batch 大小，需根据 GPU 显存和序列长度合理设置。

## 18.8 评估结果的保存与可视化

评估完成后，结果以 JSON 格式保存到输出目录，包含每个学科的准确率和整体平均值：

```python
def _save_results(self, results: dict):
    output = {
        "task": self.eval_args.task,
        "n_shot": self.eval_args.n_shot,
        "results": results,
        "average": sum(results.values()) / len(results),
    }
    with open(os.path.join(self.eval_args.output_dir, "eval_results.json"), "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
```

结果按学科分类汇总，便于定位模型在特定领域的薄弱环节。与 `lm-evaluation-harness` 相比，LLaMA-Factory 的评估模块更加轻量，专注于常见中英文基准的快速评估，而 `lm-evaluation-harness` 提供了更丰富的任务库和更灵活的评估配置。两者各有适用场景，前者适合快速验证微调效果，后者适合全面的模型能力基准测试。

## 18.9 自定义评估任务的接入

用户可以通过遵循标准数据格式添加自定义评估任务。只需准备包含 `question`、`A`、`B`、`C`、`D` 和 `answer` 列的 CSV 文件，放置在指定的数据目录下，并在任务映射中注册即可。评估框架会自动处理数据加载、prompt 构建和指标计算，大幅降低了自定义评估的接入成本。
