# 第16章 Web UI

## 16.1 Web UI 模块概述

LLaMA-Factory 提供了基于 Gradio 的 Web UI，使用户无需编写代码即可完成模型微调、评估和对话测试的全流程操作。整个 Web UI 的源码位于 `src/llamafactory/webui/` 目录下，采用模块化设计，将界面渲染、状态管理和业务逻辑清晰分离。

```
src/llamafactory/webui/
    __init__.py
    interface.py      # 主界面入口
    components/        # UI 组件目录
        top.py         # 顶部模型选择面板
        train.py       # 训练参数面板
        eval.py        # 评估参数面板
        infer.py       # 推理对话面板
        export.py      # 模型导出面板
    manager.py         # 核心状态管理器
    runner.py          # 训练任务运行器
    locales.py         # 多语言支持
    common.py          # 公共工具函数
    css.py             # 自定义样式
```

## 16.2 Manager 类的设计

### 16.2.1 状态管理模式

`Manager` 类是 Web UI 的核心控制器，负责协调各界面组件之间的状态同步和事件响应。其设计采用了集中式状态管理的思想，所有可变状态都由 `Manager` 统一维护：

```python
class Manager:
    def __init__(self):
        self.running = False
        self.aborted = False
        self.running_data = {}  # 当前训练任务的参数快照
        self.log_handler = LogHandler()

    def get_base_elems(self):
        """返回基础界面元素的引用字典"""
        return {
            "lang": self.lang,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "finetuning_type": self.finetuning_type,
            "adapter_path": self.adapter_path,
        }

    def set_abort(self):
        """设置中止标记，训练循环会在下一个 step 检查此标记"""
        self.aborted = True
```

`Manager` 通过 Gradio 的 `State` 对象在各组件间传递状态。当用户在模型选择面板切换模型时，`Manager` 会触发级联更新，自动刷新相关联的数据集列表、适配器列表等下游组件。

### 16.2.2 Runner 训练运行器

`Runner` 类封装了训练任务的生命周期管理。当用户在界面上点击"开始训练"按钮时，`Runner` 收集所有面板的参数，构建完整的训练命令，并通过子进程启动训练：

```python
class Runner:
    def run_train(self, args):
        """启动训练子进程"""
        cmd = self._build_command(args)
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )
        self.thread = threading.Thread(target=self._monitor_process)
        self.thread.start()

    def _monitor_process(self):
        """在后台线程中监控训练进度"""
        for line in iter(self.process.stdout.readline, b''):
            self.log_handler.append(line.decode())
```

使用子进程而非直接在主进程中训练有两个关键优势：一是训练过程的崩溃不会影响 Web UI 的可用性；二是可以在训练过程中保持界面的交互响应。

## 16.3 界面组件组织

### 16.3.1 模型选择面板

顶部面板（`top.py`）提供模型相关的基础配置，包括模型名称选择（从预置的模型注册表中加载可选列表）、模型路径输入、微调方法选择（Full/Freeze/LoRA/QLoRA）以及适配器路径选择。模型注册表维护了主流开源模型的元信息，包括模型架构、默认模板和推荐参数：

```python
# 模型注册表示例结构
SUPPORTED_MODELS = {
    "LLaMA-3-8B-Chat": {
        "hf_hub_url": "meta-llama/Meta-Llama-3-8B-Instruct",
        "template": "llama3",
        "default_module": "q_proj,v_proj",
    },
    "Qwen2-7B-Chat": {
        "hf_hub_url": "Qwen/Qwen2-7B-Instruct",
        "template": "qwen",
        "default_module": "q_proj,v_proj",
    },
}
```

### 16.3.2 训练参数面板

训练面板（`train.py`）是最复杂的组件，包含数十个可调参数。这些参数按逻辑分组排列：基础训练参数（学习率、batch size、epoch 数量）、LoRA 参数（rank、alpha、target modules）、量化参数（量化位数、量化类型）以及高级参数（梯度累积、warmup 步数、调度器类型）等。面板内部通过 Gradio 的 `Accordion` 组件实现折叠式布局，将高级参数默认隐藏，保持界面的简洁性。

## 16.4 多语言支持实现

LLaMA-Factory 的 Web UI 支持中英日韩等多种语言的界面显示。多语言实现基于字典映射方案，所有界面文本集中存储在 `locales.py` 中：

```python
LOCALES = {
    "model_name": {
        "en": {"label": "Model name", "info": "Select the model to use"},
        "zh": {"label": "模型名称", "info": "选择要使用的模型"},
        "ja": {"label": "モデル名", "info": "使用するモデルを選択"},
    },
    "learning_rate": {
        "en": {"label": "Learning rate", "info": "Initial learning rate for AdamW"},
        "zh": {"label": "学习率", "info": "AdamW 优化器的初始学习率"},
    },
    # ...更多组件的多语言文本
}
```

语言切换通过 `Manager` 管理的全局 `lang` 状态实现。当用户切换语言时，所有组件的 `label`、`info` 和 `placeholder` 属性会实时更新。这种设计避免了页面重载，提供了流畅的切换体验。

## 16.5 实时监控与可视化

### 16.5.1 训练日志实时展示

训练日志的实时展示通过定时轮询机制实现。`LogHandler` 维护一个线程安全的日志缓冲区，前端通过 Gradio 的 `Timer` 组件定期拉取新增日志内容：

```python
class LogHandler:
    def __init__(self):
        self.log_buffer = []
        self.lock = threading.Lock()

    def append(self, text):
        with self.lock:
            self.log_buffer.append(text)

    def read_and_clear(self):
        with self.lock:
            logs = "".join(self.log_buffer)
            self.log_buffer.clear()
            return logs
```

### 16.5.2 Loss 曲线可视化

训练过程中的 loss 变化通过解析训练日志中的 JSON 格式指标数据来提取。LLaMA-Factory 利用 Gradio 的绘图组件将 loss 数据渲染为实时更新的折线图，用户可以直观地观察训练收敛情况。学习率曲线、评估指标等也以类似方式呈现在监控面板中。

## 16.6 Web UI 与 CLI 的参数映射

Web UI 的每个界面元素都对应一个 CLI 参数。`Manager` 内部维护了完整的映射关系，确保通过 Web UI 配置的训练任务与通过命令行启动的任务行为完全一致。用户还可以通过界面上的"导出命令"功能，将当前面板配置导出为等价的 CLI 命令或 YAML 配置文件，便于在生产环境中复用。

## 16.7 安全性与扩展性

### 16.7.1 认证机制

在多用户共享环境中，Web UI 通过 Gradio 的内置认证功能提供基本的访问控制。用户可以通过环境变量或启动参数设置用户名和密码。对于更复杂的认证需求，可以在反向代理层（如 Nginx）实施 OAuth 或 SSO 集成。

### 16.7.2 自定义扩展

Web UI 的模块化设计使得自定义扩展相对容易。添加新的训练参数只需在对应的组件文件中增加 Gradio 控件，并在 `Manager` 的参数映射中注册即可。添加新的模型类型则需要在模型注册表中增加相应条目。LLaMA-Factory 的插件式架构确保了这些扩展不会影响核心代码的稳定性。
