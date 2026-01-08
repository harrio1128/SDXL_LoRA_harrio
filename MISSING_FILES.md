# 缺失文件说明

由于您的环境无法连接 Hugging Face 服务器，自动模型转换未能完全完成。
我们已经成功从 `.safetensors` 文件中提取了核心的 **UNet** 和 **VAE** 权重，但缺少 **Tokenizer** 和 **Text Encoder** 的配置文件（这些文件无法从 safetensors 中提取，必须下载）。

请您手动下载以下文件，并严格按照目录结构放置在 `models/sdxl-base-1.0` 目录下。

## 目录结构预览

您的 `models/sdxl-base-1.0` 目录最终应该长这样：

```text
models/sdxl-base-1.0/
├── unet/ (已存在，无需操作)
├── vae/  (已存在，无需操作)
├── scheduler/
│   └── scheduler_config.json
├── text_encoder/
│   └── config.json
├── text_encoder_2/
│   └── config.json
├── tokenizer/
│   ├── vocab.json
│   ├── merges.txt
│   ├── tokenizer_config.json
│   └── special_tokens_map.json
└── tokenizer_2/
    ├── vocab.json
    ├── merges.txt
    ├── tokenizer_config.json
    └── special_tokens_map.json
```

## 下载链接

所有文件都是纯文本 JSON 或 TXT，非常小。您可以右键另存为。

### 1. Scheduler (调度器配置)
*   **目标路径**: `models/sdxl-base-1.0/scheduler/scheduler_config.json`
*   **下载地址**: [scheduler_config.json](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/raw/main/scheduler/scheduler_config.json)

### 2. Tokenizer 1 (CLIP-ViT-Large)
*   **目标目录**: `models/sdxl-base-1.0/tokenizer/`
*   **下载地址**:
    *   [vocab.json](https://huggingface.co/openai/clip-vit-large-patch14/raw/main/vocab.json)
    *   [merges.txt](https://huggingface.co/openai/clip-vit-large-patch14/raw/main/merges.txt)
    *   [tokenizer_config.json](https://huggingface.co/openai/clip-vit-large-patch14/raw/main/tokenizer_config.json)
    *   [special_tokens_map.json](https://huggingface.co/openai/clip-vit-large-patch14/raw/main/special_tokens_map.json)

### 3. Tokenizer 2 (OpenCLIP-BigG)
*   **目标目录**: `models/sdxl-base-1.0/tokenizer_2/`
*   **下载地址**:
    *   [vocab.json](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/raw/main/vocab.json)
    *   [merges.txt](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/raw/main/merges.txt)
    *   [tokenizer_config.json](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/raw/main/tokenizer_config.json)
    *   [special_tokens_map.json](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/raw/main/special_tokens_map.json)

### 4. Text Encoder Configs
注意：这里只需要 config.json。权重将通过脚本从 safetensors 加载。

*   **目标路径**: `models/sdxl-base-1.0/text_encoder/config.json`
    *   **下载地址**: [config.json](https://huggingface.co/openai/clip-vit-large-patch14/raw/main/config.json)

*   **目标路径**: `models/sdxl-base-1.0/text_encoder_2/config.json`
    *   **下载地址**: [config.json](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k/raw/main/config.json)

---
完成上述文件放置后，请运行 `bash run_lora_train.sh` 即可开始训练。
