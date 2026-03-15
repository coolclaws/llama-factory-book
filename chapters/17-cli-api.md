# 第17章 CLI 与 API

## 17.1 __main__.py 入口点与 CLI 架构

LLaMA-Factory 的命令行入口通过 `setuptools` 的 `console_scripts` 机制注册，在 `setup.py` 中定义了 `llamafactory-cli = llamafactory.cli:main` 入口点。用户安装后即可通过 `llamafactory-cli` 命令访问所有功能。

`cli.py` 是整个命令行系统的调度中心，其核心是一个命令映射字典，将子命令名称与对应的处理函数关联：

```python
COMMAND_MAP = {
    "train": run_exp,
    "chat": run_chat,
    "eval": run_eval,
    "export": export_model,
    "api": run_api,
    "webui": run_web_ui,
    "webchat": run_web_chat,
    "version": print_version,
}

def main():
    command = sys.argv[1] if len(sys.argv) > 1 else None
    if command in COMMAND_MAP:
        COMMAND_MAP[command]()
    else:
        print("Usage: llamafactory-cli <command> [args]")
        print(f"Available commands: {', '.join(COMMAND_MAP.keys())}")
```

这种设计模式简洁而高效，每个子命令对应一个独立的模块函数，便于维护和扩展。新增子命令只需在映射表中添加条目，并实现对应的处理函数即可。

## 17.2 HfArgumentParser 参数解析流程

LLaMA-Factory 的参数解析建立在 HuggingFace Transformers 的 `HfArgumentParser` 之上。核心解析逻辑位于 `src/llamafactory/hparams/parser.py` 中的 `read_args` 函数。该函数实现了灵活的多源参数加载机制：

```python
def read_args() -> tuple:
    parser = HfArgumentParser((
        ModelArguments,
        DataArguments,
        TrainingArguments,
        FinetuningArguments,
        GeneratingArguments,
    ))

    if sys.argv[1].endswith((".yaml", ".yml")):
        # 从 YAML 文件加载参数
        config = yaml.safe_load(open(sys.argv[1]))
        # 合并命令行覆盖参数
        for arg in sys.argv[2:]:
            key, value = arg.split("=", 1)
            config[key] = value
        args = parser.parse_dict(config)
    else:
        args = parser.parse_args_into_dataclasses()

    return args
```

参数被分散到多个类型化的 `dataclass` 中，每个 `dataclass` 负责一组相关配置。`ModelArguments` 管理模型路径和量化选项，`DataArguments` 管理数据集和预处理参数，`FinetuningArguments` 管理微调策略（如 LoRA 秩和目标模块）。这种分层设计既保证了类型安全，又使各模块的职责清晰分离。

### 17.2.1 YAML 配置文件加载机制

YAML 配置是 LLaMA-Factory 推荐的参数传递方式。典型的配置文件结构如下：

```python
# 通过 yaml.safe_load 加载后得到的字典
config = {
    "model_name_or_path": "meta-llama/Llama-3-8B",
    "stage": "sft",
    "finetuning_type": "lora",
    "lora_rank": 8,
    "dataset": "alpaca_en",
    "output_dir": "./output",
    "per_device_train_batch_size": 4,
}
```

YAML 加载后的字典会传入 `HfArgumentParser.parse_dict()` 方法，该方法自动将键值对映射到对应的 `dataclass` 字段。如果字段不存在于任何 `dataclass` 中，解析器将抛出错误，这提供了严格的参数校验。

命令行覆盖机制允许用户在指定 YAML 文件的同时，通过 `key=value` 格式覆盖特定参数，这在实验调参时非常实用。

## 17.3 CLI 子命令设计

五个核心子命令覆盖了模型全生命周期的关键环节：

- **train**：调用 `run_exp()`，启动训练流程。支持 SFT、RLHF、DPO 等多种训练阶段。
- **chat**：调用 `run_chat()`，启动交互式命令行对话。加载模型后进入 REPL 循环。
- **eval**：调用 `run_eval()`，在 MMLU、C-Eval 等基准上评估模型。
- **export**：调用 `export_model()`，合并 adapter 并导出完整模型。
- **api**：调用 `run_api()`，启动 OpenAI 兼容的 API 服务器。

每个子命令内部都会首先调用参数解析函数获取配置，然后根据配置构建相应的处理管线。

## 17.4 API 服务器实现

### 17.4.1 基于 uvicorn 的 OpenAI 兼容 API

API 服务器的实现位于 `src/llamafactory/api/` 目录下，核心模块包括 `app.py`（应用初始化）、`chat.py`（对话逻辑）和 `protocol.py`（请求响应协议定义）。

```python
# app.py 核心启动逻辑
from fastapi import FastAPI
import uvicorn

def create_app(chat_model) -> FastAPI:
    app = FastAPI()
    app.state.chat_model = chat_model

    @app.post("/v1/chat/completions")
    async def create_chat_completion(request: ChatCompletionRequest):
        return await chat_completion(request, chat_model)

    @app.get("/v1/models")
    async def list_models():
        return ModelList(data=[ModelCard(id=chat_model.model_id)])

    return app

def run_api():
    model_args, data_args, finetuning_args, generating_args = read_args()
    chat_model = ChatModel(model_args, data_args, finetuning_args, generating_args)
    app = create_app(chat_model)
    uvicorn.run(app, host="0.0.0.0", port=model_args.api_port)
```

`protocol.py` 定义了与 OpenAI API 完全兼容的 Pydantic 数据模型，包括 `ChatCompletionRequest`、`ChatCompletionResponse`、`ChatCompletionStreamChoice` 等。这确保了使用 OpenAI SDK 的客户端可以无缝切换到 LLaMA-Factory 的推理服务。

### 17.4.2 /v1/chat/completions 端点实现

该端点是 API 服务的核心。`chat.py` 中的处理函数根据请求中的 `stream` 字段决定返回方式：

```python
async def chat_completion(request: ChatCompletionRequest, chat_model: ChatModel):
    messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]

    if request.stream:
        return EventSourceResponse(
            stream_chat_completion(messages, request, chat_model),
            media_type="text/event-stream"
        )

    # 非流式响应
    response_text = await chat_model.achat(
        messages,
        temperature=request.temperature,
        top_p=request.top_p,
        max_tokens=request.max_tokens,
    )
    return create_chat_completion_response(response_text, request.model)
```

### 17.4.3 流式响应的 SSE 实现

流式响应使用 Server-Sent Events（SSE）协议，通过 `sse-starlette` 库的 `EventSourceResponse` 实现。生成器函数逐 token 产出数据：

```python
async def stream_chat_completion(messages, request, chat_model):
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"

    async for token in chat_model.astream_chat(
        messages,
        temperature=request.temperature,
        top_p=request.top_p,
    ):
        chunk = ChatCompletionStreamResponse(
            id=completion_id,
            choices=[ChatCompletionStreamChoice(
                index=0,
                delta=ChatCompletionMessage(role="assistant", content=token),
                finish_reason=None,
            )]
        )
        yield json.dumps(chunk.model_dump(), ensure_ascii=False)

    # 发送终止标记
    final_chunk = ChatCompletionStreamResponse(
        id=completion_id,
        choices=[ChatCompletionStreamChoice(
            index=0,
            delta=ChatCompletionMessage(),
            finish_reason="stop",
        )]
    )
    yield json.dumps(final_chunk.model_dump(), ensure_ascii=False)
    yield "[DONE]"
```

每个 SSE 事件以 `data:` 前缀发送，客户端通过解析 JSON 数据获取增量 token。`[DONE]` 标记表示生成结束，与 OpenAI API 的行为完全一致。

## 17.5 并发请求处理与认证

FastAPI 基于 ASGI 的异步架构天然支持并发请求处理。`ChatModel` 内部通过信号量或锁机制控制对 GPU 资源的并发访问，避免显存溢出。API 服务支持通过 `api_key` 参数配置认证令牌，请求头中需携带 `Authorization: Bearer <token>` 进行身份验证。

```python
@app.middleware("http")
async def check_api_key(request: Request, call_next):
    if api_key and request.url.path.startswith("/v1"):
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer ") or auth_header[7:] != api_key:
            return JSONResponse(status_code=401, content={"error": "Invalid API key"})
    return await call_next(request)
```

这种中间件模式在不影响核心业务逻辑的前提下，提供了统一的认证层。对于生产环境部署，建议结合反向代理（如 Nginx）实现更细粒度的限流和负载均衡策略。
