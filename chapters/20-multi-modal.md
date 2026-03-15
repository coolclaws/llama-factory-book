# 第20章 多模态支持

## 20.1 VLM 架构概述

视觉语言模型（Vision-Language Model, VLM）是将视觉理解能力与语言生成能力融合的多模态架构。其核心组成包括三部分：视觉编码器（Vision Encoder）负责将图像转换为特征向量，投影层（Projection Layer）将视觉特征映射到语言模型的嵌入空间，语言模型（Language Model）基于融合后的多模态表示生成文本响应。

LLaMA-Factory 通过插件化的多模态架构支持多种 VLM 的微调。`mm_plugin`（多模态插件）机制是这一设计的核心，它将不同 VLM 的图像处理逻辑抽象为统一接口：

```python
def get_mm_plugin(model_type: str, **kwargs):
    """根据模型类型获取对应的多模态插件"""
    MM_PLUGIN_MAP = {
        "llava": LlavaPlugin,
        "qwen2_vl": Qwen2VLPlugin,
        "internvl": InternVLPlugin,
        "paligemma": PaliGemmaPlugin,
        "mllama": MLlamaPlugin,
    }
    plugin_class = MM_PLUGIN_MAP.get(model_type)
    if plugin_class is None:
        raise ValueError(f"Unsupported multimodal model type: {model_type}")
    return plugin_class(**kwargs)
```

每个插件实现了 `process_messages()`、`get_mm_inputs()` 等关键方法，屏蔽了不同 VLM 在图像处理和特征注入方面的差异。

## 20.2 支持的多模态模型

### 20.2.1 LLaVA 系列

LLaVA（Large Language and Vision Assistant）是最经典的开源 VLM 之一。其架构使用 CLIP ViT-L/14 作为视觉编码器，通过一个线性投影层将视觉 token 映射到 LLM 的词嵌入空间。LLaMA-Factory 支持 LLaVA-1.5 和 LLaVA-NeXT 的微调。

```python
class LlavaPlugin(BaseMultiModalPlugin):
    def process_messages(self, messages, images):
        """处理 LLaVA 格式的多模态消息"""
        processed = []
        for msg in messages:
            content = msg["content"]
            if "<image>" in content and images:
                # 将 <image> 占位符替换为视觉 token 序列
                image_token = self.image_token * self.num_image_tokens
                content = content.replace("<image>", image_token)
            processed.append({"role": msg["role"], "content": content})
        return processed
```

### 20.2.2 Qwen-VL 系列

Qwen-VL 和 Qwen2-VL 采用了动态分辨率的视觉编码方案，能够处理不同尺寸的输入图像而不丢失细节。其视觉编码器会根据图像的实际分辨率动态生成不同数量的视觉 token：

```python
class Qwen2VLPlugin(BaseMultiModalPlugin):
    def get_mm_inputs(self, images, processor):
        """处理 Qwen2-VL 的动态分辨率输入"""
        image_inputs = processor.image_processor(
            images=images,
            return_tensors="pt",
        )
        # Qwen2-VL 使用 3D 位置编码处理不同分辨率
        # 视觉 token 数量随图像分辨率动态变化
        return {
            "pixel_values": image_inputs["pixel_values"],
            "image_grid_thw": image_inputs["image_grid_thw"],
        }
```

### 20.2.3 InternVL 系列

InternVL 使用 InternViT 作为视觉编码器，通过动态高分辨率策略将输入图像分割为多个子图分别编码，然后拼接特征。LLaMA-Factory 对 InternVL 的支持包括了这种多子图处理逻辑。

## 20.3 图像处理 Pipeline

### 20.3.1 ImageProcessor 集成

图像处理是多模态推理的第一步。LLaMA-Factory 利用 HuggingFace Transformers 提供的 `AutoProcessor` 或 `AutoImageProcessor` 加载与模型匹配的图像处理器：

```python
def load_processor(model_args):
    """加载多模态处理器"""
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
    )
    # processor 通常包含：
    # - tokenizer: 文本分词器
    # - image_processor: 图像预处理器
    return processor
```

`ImageProcessor` 负责图像的标准化预处理，包括尺寸缩放、中心裁剪、像素归一化等操作。不同模型的 `ImageProcessor` 配置不同，例如 LLaVA 使用 `CLIPImageProcessor`（将图像缩放至 336x336），而 Qwen2-VL 支持动态分辨率输入。

### 20.3.2 多模态数据格式设计

LLaMA-Factory 定义了统一的多模态数据格式，支持在 `dataset_info.json` 中声明图像字段：

```python
# dataset_info.json 中的多模态数据集定义
{
    "llava_sft": {
        "file_name": "llava_sft_data.json",
        "formatting": "sharegpt",
        "columns": {
            "messages": "conversations",
            "images": "images"
        }
    }
}

# 数据样本格式
{
    "conversations": [
        {"from": "human", "value": "<image>\n请描述这张图片的内容。"},
        {"from": "gpt", "value": "这张图片展示了一只橘色的猫..."}
    ],
    "images": ["cat.jpg"]
}
```

`images` 字段支持本地路径和 URL，系统在数据加载阶段自动解析图像来源并进行预处理。

## 20.4 图文混合输入的 Tokenization

多模态 tokenization 的核心挑战在于将视觉信息嵌入到文本 token 序列中。不同模型采用不同的策略，但基本思路一致——在文本序列中插入特殊的图像占位 token：

```python
def tokenize_multimodal(messages, tokenizer, image_processor, images):
    """多模态输入的 tokenization"""
    # 步骤 1：处理图像，获取视觉特征
    pixel_values = image_processor(images, return_tensors="pt")["pixel_values"]

    # 步骤 2：计算每张图像对应的视觉 token 数量
    num_image_tokens = calculate_image_tokens(pixel_values, image_processor)

    # 步骤 3：构建包含图像占位符的文本
    text = messages[0]["content"]
    # <image> 占位符会被展开为 num_image_tokens 个 <img_token>
    text = text.replace("<image>", "<img_token>" * num_image_tokens)

    # 步骤 4：文本 tokenization
    input_ids = tokenizer.encode(text, add_special_tokens=True)

    return {
        "input_ids": input_ids,
        "pixel_values": pixel_values,
        "image_token_indices": find_image_token_positions(input_ids),
    }
```

模型在前向传播时，会将图像占位 token 的嵌入替换为视觉编码器输出的特征向量，从而实现图文信息的融合。

## 20.5 视觉编码器的冻结与微调策略

多模态微调中，视觉编码器的训练策略直接影响效果和成本。LLaMA-Factory 提供了灵活的冻结配置：

```python
def configure_visual_encoder(model, finetuning_args):
    """配置视觉编码器的训练策略"""
    if finetuning_args.freeze_vision_tower:
        # 完全冻结视觉编码器，只训练语言模型和投影层
        for name, param in model.named_parameters():
            if "vision_tower" in name or "vision_encoder" in name:
                param.requires_grad = False

    elif finetuning_args.visual_encoder_lr is not None:
        # 使用不同的学习率训练视觉编码器
        # 通常视觉编码器的学习率设为语言模型的 1/10
        visual_params = [p for n, p in model.named_parameters()
                        if "vision" in n]
        other_params = [p for n, p in model.named_parameters()
                       if "vision" not in n]

        optimizer_groups = [
            {"params": visual_params, "lr": finetuning_args.visual_encoder_lr},
            {"params": other_params, "lr": finetuning_args.learning_rate},
        ]
```

常见策略包括：完全冻结视觉编码器（最节省资源，适合数据量较少的场景）、使用差异化学习率（视觉编码器使用更低的学习率）、以及全参数微调（效果最好但成本最高）。在 LoRA 微调中，通常只在语言模型部分添加 LoRA adapter，视觉编码器保持冻结。

## 20.6 多模态 SFT 的数据组织

多模态监督微调（SFT）的数据组织需要特别关注图像加载效率。LLaMA-Factory 采用了惰性加载（lazy loading）策略，在构建数据集时只记录图像路径，在实际取样时才加载和处理图像：

```python
class MultiModalDataset(Dataset):
    def __init__(self, data_path, image_dir, processor):
        self.data = json.load(open(data_path))
        self.image_dir = image_dir
        self.processor = processor
        # 初始化时不加载图像，仅存储元信息

    def __getitem__(self, idx):
        item = self.data[idx]

        # 惰性加载：在取样时才读取图像
        images = []
        for img_path in item.get("images", []):
            full_path = os.path.join(self.image_dir, img_path)
            image = Image.open(full_path).convert("RGB")
            images.append(image)

        # 处理图像和文本
        mm_inputs = self.processor(
            text=item["conversations"],
            images=images,
            return_tensors="pt",
        )
        return mm_inputs
```

这种策略避免了在数据预处理阶段将所有图像加载到内存中，特别适合大规模多模态数据集。配合 DataLoader 的多进程预取机制，可以实现训练过程中的数据加载与计算重叠。

## 20.7 视频理解模型的支持

LLaMA-Factory 也扩展了对视频理解模型的支持。视频输入被分解为多帧图像处理，每帧独立通过视觉编码器提取特征，然后按时序拼接送入语言模型：

```python
def process_video(video_path, max_frames=8, processor=None):
    """视频帧采样与处理"""
    import decord
    video_reader = decord.VideoReader(video_path)
    total_frames = len(video_reader)

    # 均匀采样 max_frames 帧
    indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
    frames = video_reader.get_batch(indices).asnumpy()

    # 将每帧转换为 PIL Image 并通过 processor 处理
    images = [Image.fromarray(frame) for frame in frames]
    return processor.image_processor(images, return_tensors="pt")
```

视频理解模型如 Qwen2-VL 原生支持视频输入，其数据格式在 `images` 字段中使用视频文件路径，系统自动识别并执行帧采样。

## 20.8 多模态训练的显存优化

多模态训练的显存需求显著高于纯文本训练，因为视觉编码器、投影层和语言模型需要同时驻留在 GPU 中。LLaMA-Factory 提供了多种显存优化策略：

```python
# 1. 冻结视觉编码器，减少梯度存储
freeze_vision_tower: true

# 2. 使用 gradient_checkpointing 降低激活值显存
gradient_checkpointing: true

# 3. 结合 LoRA 微调，只训练少量参数
finetuning_type: lora
lora_target: q_proj,v_proj  # 仅在语言模型的注意力层添加 LoRA

# 4. 使用 DeepSpeed ZeRO 进行显存分片
deepspeed: ds_config_zero2.json
```

冻结视觉编码器是最有效的显存优化手段，可以将显存需求降低约 30-40%。结合 LoRA 微调和梯度检查点技术，可以在单张消费级 GPU 上完成中等规模 VLM 的微调。图像分辨率也是显存消耗的关键因素，降低输入分辨率或减少每个样本的图像数量可以进一步降低显存压力。

## 20.9 多模态评估方法

多模态模型的评估需要同时考量视觉理解和语言生成能力。LLaMA-Factory 支持在多模态基准上进行评估，常用的评估数据集包括 VQA（Visual Question Answering）、TextVQA 和 MMBench 等。评估流程与文本评估类似，区别在于输入中包含图像信息。评估指标根据任务类型不同而异：选择题类任务使用准确率，开放式生成任务使用 BLEU、CIDEr 等自动评估指标，或借助 GPT-4V 等强模型进行评判。
