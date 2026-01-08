#!/bin/bash

# SDXL LoRA 微调启动脚本
# ==========================================
# 前置要求：
# 1. 请确保已阅读 MISSING_FILES.md 并手动下载了缺失的配置文件到 models/sdxl-base-1.0 目录。
# 2. 确保 .venv 虚拟环境已创建。
# ==========================================

# 1. 激活虚拟环境
source .venv/bin/activate

# 2. 设置环境变量
# 开启混合精度加速
export ACCELERATE_MIXED_PRECISION="fp16"
# 设置 Hugging Face 缓存目录 (避免权限问题)
export HF_HOME="$HOME/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
# 强制离线模式 (防止脚本尝试联网)
export TRANSFORMERS_OFFLINE="1"
export HF_HUB_OFFLINE="1"

# 3. 运行训练脚本
# 注意：pretrained_model_name_or_path 指向转换后的模型目录。

echo "开始训练..."
echo "正在使用模型目录: ./models/sdxl-base-1.0"
echo "正在使用数据集目录: ./dataset/train"

accelerate launch src/train_text_to_image_lora_sdxl.py \
  --pretrained_model_name_or_path="./models/sdxl-base-1.0" \
  --train_data_dir="./dataset/train" \
  --caption_column="text" \
  --resolution=1024 \
  --random_flip \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_steps=1000 \
  --checkpointing_steps=200 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --mixed_precision="fp16" \
  --seed=42 \
  --output_dir="./sdxl-lora-output" \
  --validation_prompt="Tibetan urine diagnosis, Reddish or pinkish urine" \
  --validation_epochs=10 \
  --report_to="tensorboard"

echo "训练结束！请检查 report 目录下的报告和 sdxl-lora-output 目录下的模型权重。"
