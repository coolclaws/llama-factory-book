# 第15章 vLLM 推理

## 15.1 vLLM 集成概述

vLLM 是一个高性能的大语言模型推理引擎，其核心创新在于 PagedAttention 技术，能够显著提升推理吞吐量。LLaMA-Factory 将 vLLM 作为推理后端之一集成到框架中，用户可以通过统一的 `ChatModel` 接口无缝切换 HuggingFace 原生推理和 vLLM 加速推理。

## 15.2 ChatModel 类的设计与实现

### 15.2.1 统一推理接口

`ChatModel` 是 LLaMA-Factory 推理模块的核心类，它封装了不同推理后端的差异，向上层提供统一的对话接口。其设计遵循策略模式（Strategy Pattern），根据配置参数选择具体的推理引擎：

```python
class ChatModel:
    def __init__(self, args=None, lazy_init=True):
        model_args, data_args, finetuning_args, generating_args = ...
        self.engine_type = model_args.infer_backend  # "huggingface" or "vllm"

        if self.engine_type == "huggingface":
            self.engine = HuggingfaceEngine(model_args, data_args, finetuning_args, generating_args)
        elif self.engine_type == "vllm":
            self.engine = VllmEngine(model_args, data_args, finetuning_args, generating_args)

    def chat(self, messages, system=None, **kwargs):
        """统一的对话接口"""
        return self.engine.chat(messages, system, **kwargs)

    def stream_chat(self, messages, system=None, **kwargs):
        """统一的流式对话接口"""
        yield from self.engine.stream_chat(messages, system, **kwargs)
```

### 15.2.2 引擎基类设计

各推理引擎共享一个抽象基类 `BaseEngine`，定义了 `chat`、`stream_chat` 和 `get_scores` 等核心方法。这种设计使得新增推理后端只需实现基类接口即可，符合开闭原则（Open-Closed Principle）。

## 15.3 PagedAttention 原理

PagedAttention 是 vLLM 的核心技术，它借鉴了操作系统虚拟内存管理的思想来管理 KV Cache。传统推理框架为每个请求预分配连续的 KV Cache 内存空间，由于序列长度的不确定性，这种方式会导致严重的内存碎片和浪费。

PagedAttention 将 KV Cache 划分为固定大小的"页"（block），每页存储固定数量 token 的键值对。不同请求的 KV Cache 可以分布在不连续的物理内存页上，通过页表（block table）进行映射。这种机制使得内存利用率从传统方案的约 20-40% 提升至接近 100%，从而在相同硬件条件下支持更大的批处理规模。

## 15.4 vLLM 后端的加载与配置

### 15.4.1 VllmEngine 初始化

LLaMA-Factory 中的 `VllmEngine` 类负责 vLLM 推理引擎的初始化和管理：

```python
class VllmEngine(BaseEngine):
    def __init__(self, model_args, data_args, finetuning_args, generating_args):
        from vllm import AsyncLLMEngine, AsyncEngineArgs

        engine_args = AsyncEngineArgs(
            model=model_args.model_name_or_path,
            trust_remote_code=True,
            dtype=model_args.compute_dtype,
            max_model_len=model_args.vllm_maxlen,
            tensor_parallel_size=model_args.vllm_gpu_util,
            gpu_memory_utilization=model_args.vllm_gpu_util,
            enforce_eager=model_args.vllm_enforce_eager,
            enable_lora=finetuning_args.finetuning_type == "lora",
        )
        self.model = AsyncLLMEngine.from_engine_args(engine_args)
```

`AsyncLLMEngine` 的使用使得引擎能够处理并发请求，这在 API 服务场景下至关重要。`gpu_memory_utilization` 参数控制 vLLM 可使用的 GPU 显存比例，默认为 0.9，预留 10% 的显存余量用于临时分配。

### 15.4.2 推理参数配置

vLLM 推理支持丰富的采样参数，LLaMA-Factory 通过 `generating_args` 统一管理这些参数：

```python
from vllm import SamplingParams

sampling_params = SamplingParams(
    temperature=generating_args.temperature,   # 控制随机性，0 为贪心解码
    top_p=generating_args.top_p,               # 核采样概率阈值
    top_k=generating_args.top_k,               # Top-K 采样
    repetition_penalty=generating_args.repetition_penalty,  # 重复惩罚
    max_tokens=generating_args.max_new_tokens, # 最大生成长度
    stop=stop_token_ids,                       # 停止标记
)
```

`temperature` 控制生成的随机性，值为 0 时退化为贪心解码，值越大输出越多样。`top_p` 和 `top_k` 分别从概率累积和候选数量两个维度限制采样范围。`repetition_penalty` 对已生成的 token 施加惩罚，避免重复输出。

## 15.5 流式生成的实现

流式生成（streaming）允许在推理过程中逐步返回生成的 token，而非等待完整序列生成后一次性返回。这对于用户交互体验至关重要。LLaMA-Factory 的 vLLM 流式生成基于异步生成器实现：

```python
async def stream_chat(self, messages, system=None, **kwargs):
    prompt = self.template.format_messages(messages, system)
    request_id = str(uuid.uuid4())
    results_generator = self.model.generate(prompt, sampling_params, request_id)

    async for request_output in results_generator:
        # 每次迭代返回到目前为止的完整输出
        text = request_output.outputs[0].text
        yield text  # 逐步返回新生成的内容
```

vLLM 的连续批处理（continuous batching）机制确保流式生成不会影响整体吞吐量。新请求可以随时加入正在执行的批次，已完成的请求也会立即释放资源。

## 15.6 与 HuggingFace generate() 的对比

HuggingFace 的 `model.generate()` 方法是最通用的推理方式，但在吞吐量方面存在明显局限。其主要瓶颈在于：静态批处理导致短序列需要等待长序列完成；KV Cache 的连续内存分配造成内存碎片；缺乏请求级别的调度机制。

vLLM 通过 PagedAttention、连续批处理和高效的请求调度，在高并发场景下通常能实现 2-4 倍甚至更高的吞吐量提升。但 HuggingFace 推理在兼容性和灵活性方面更优，支持更多的模型架构和自定义生成策略。LLaMA-Factory 保留两种后端正是基于这种互补关系。

## 15.7 多 GPU 推理与 LoRA 动态加载

### 15.7.1 Tensor Parallel 配置

vLLM 原生支持张量并行（Tensor Parallelism），将模型的各层权重沿特定维度切分到多个 GPU 上。配置方式非常简洁，只需指定 `tensor_parallel_size` 参数即可。LLaMA-Factory 将此参数映射为 `vllm_tensor_parallel_size`，允许用户在命令行或配置文件中指定。

### 15.7.2 LoRA 适配器动态加载

vLLM 支持在推理时动态加载 LoRA 适配器，无需将适配器权重合并到基础模型中。这使得单个 vLLM 实例可以同时服务多个 LoRA 变体。LLaMA-Factory 通过 `enable_lora` 参数开启此功能，并在推理请求中指定适配器路径。这种设计在多租户服务场景中非常有价值，多个用户的个性化模型可以共享同一基础模型的 KV Cache 和计算资源。
