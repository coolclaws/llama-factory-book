## 附录A 源码阅读路径

阅读大型开源项目的源码是一项系统性工程。LLaMA-Factory 代码量虽然不算庞大，但模块之间的依赖关系较为复杂，如果没有清晰的阅读路径，很容易在细节中迷失方向。本附录根据不同的学习目标，为读者提供四条推荐阅读路径，并分享核心代码阅读技巧与调试建议。

### 路径一：快速上手

本路径适合刚接触 LLaMA-Factory、希望尽快理解整体流程的读者。建议按以下顺序阅读：

1. **CLI 入口**：从 `src/llamafactory/cli.py` 开始，了解命令行参数如何被解析并分发到不同的子命令（train、chat、export、eval 等）。
2. **配置解析**：进入 `src/llamafactory/hparams/` 目录，重点阅读 `model_args.py`、`data_args.py`、`finetuning_args.py`，理解各类参数的定义方式和默认值。随后阅读 `parser.py`，掌握参数合并与校验的逻辑。
3. **SFT 训练入口**：跳转到 `src/llamafactory/train/sft/workflow.py` 中的 `run_sft()` 函数，这是最常用的训练方式，也是理解整体训练流程的最佳切入点。
4. **模型加载**：阅读 `src/llamafactory/model/loader.py` 中的 `load_model_and_tokenizer()` 函数，理解模型初始化、分词器配置、适配器注入等步骤的执行顺序。

关键文件清单：`cli.py` → `hparams/parser.py` → `train/sft/workflow.py` → `model/loader.py` → `model/adapter.py`。

### 路径二：深入训练方法

本路径适合希望理解各种训练算法原理与实现细节的研究者。建议采用递进式阅读：

1. **SFT（监督微调）**：从 `train/sft/` 目录入手，阅读 `trainer.py` 中自定义 Trainer 的实现，关注 `compute_loss()` 方法中交叉熵损失的计算方式。
2. **DPO（直接偏好优化）**：进入 `train/dpo/` 目录，对比 DPO Trainer 与 SFT Trainer 的差异，重点理解偏好数据的构造方式和 DPO 损失函数的实现。
3. **PPO（近端策略优化）**：阅读 `train/ppo/` 目录，这是最复杂的训练方式，涉及奖励模型、价值头、经验回放等组件，建议结合 trl 库的源码一起阅读。
4. **KTO/ORPO/SimPO**：这些是较新的对齐算法，实现相对精简，阅读它们有助于理解如何在框架中扩展新的训练方法。

关键文件清单：`train/sft/trainer.py` → `train/dpo/trainer.py` → `train/ppo/trainer.py` → `train/kto/trainer.py` → `train/orpo/trainer.py`。

### 路径三：工程优化

本路径适合关注训练效率与部署性能的工程师。建议按照从简单到复杂的顺序阅读：

1. **LoRA 适配器**：阅读 `model/adapter.py` 中 LoRA 的初始化逻辑，理解 `target_modules` 的选择策略和秩的设置方式。
2. **QLoRA 量化**：在 LoRA 基础上，进一步阅读量化相关代码，包括 NF4 量化配置、双重量化（double quantization）的实现。关注 `BitsAndBytesConfig` 的参数传递过程。
3. **分布式训练**：阅读 FSDP 和 DeepSpeed 的配置模板（位于 `examples/` 目录下），理解不同 ZeRO 阶段的显存优化策略。关注 `train/trainer_utils.py` 中与分布式相关的辅助函数。
4. **推理优化**：阅读 vLLM 集成相关代码，了解 PagedAttention 的调用方式和推理服务的启动流程。

关键文件清单：`model/adapter.py` → `model/quantization.py` → `examples/deepspeed/` → `chat/vllm_engine.py`。

### 路径四：扩展开发

本路径适合希望为 LLaMA-Factory 贡献代码或进行二次开发的开发者：

1. **添加新模型**：阅读 `model/model_utils/` 目录，理解不同模型架构的适配方式。重点关注 `visual.py`（多模态模型）和 `embedding.py` 的实现。
2. **添加新数据集**：阅读 `data/` 目录下的 `loader.py` 和 `template.py`，理解数据集注册机制和对话模板的定义方式。在 `dataset_info.json` 中注册新数据集。
3. **添加新训练方法**：参考现有训练方法（如 KTO）的目录结构，创建新的 `workflow.py` 和 `trainer.py`，在 `train/tuner.py` 中注册新方法的入口。

关键文件清单：`data/template.py` → `data/loader.py` → `data/dataset_info.json` → `model/model_utils/` → `train/tuner.py`。

### 核心代码阅读技巧

**自顶向下法**：从 `cli.py` 的入口函数开始，沿着调用链逐层深入。遇到不理解的函数先记录下来，等整体流程清晰后再回头精读。

**对比阅读法**：将 SFT 和 DPO 的 Trainer 并排对比，差异之处往往就是算法的核心所在。同理，LoRA 和 QLoRA 的差异也仅在量化配置部分。

**断点阅读法**：不必一次读完所有代码，每次专注于一个模块，理解其输入输出接口即可。模块间的交互通过参数类（如 `ModelArguments`）传递，把握住参数流向就能理清整体架构。

### 调试与断点设置建议

推荐使用 VSCode 或 PyCharm 的调试功能进行源码阅读。以下是几个关键断点位置：

- **参数解析阶段**：在 `hparams/parser.py` 的 `get_train_args()` 返回前设置断点，检查所有参数的解析结果。
- **模型加载阶段**：在 `model/loader.py` 的 `load_model_and_tokenizer()` 函数末尾设置断点，检查模型结构和参数量。
- **数据处理阶段**：在 `data/loader.py` 的数据集加载函数中设置断点，检查预处理后的样本格式。
- **训练循环阶段**：在 `compute_loss()` 方法中设置断点，检查损失计算的中间结果。

建议使用小数据集（如 `alpaca_zh_demo`）和小模型（如 `Qwen2-0.5B`）进行调试，这样可以在普通硬件上快速完成完整的训练流程，便于反复断点调试。同时可以设置 `max_steps=3` 来缩短训练时间，专注于代码逻辑的验证。
