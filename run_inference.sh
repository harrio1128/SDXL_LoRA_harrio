#!/bin/bash

# SDXL LoRA 推理启动脚本
# ==========================================

# 1. 激活虚拟环境
source .venv/bin/activate

# 2. 设置环境变量
export HF_HOME="$HOME/.cache/huggingface"
# 强制离线模式 (防止尝试联网下载模型)
export TRANSFORMERS_OFFLINE="1"
export HF_HUB_OFFLINE="1"

echo "正在运行推理脚本..."
echo "提示: 你可以通过命令行参数覆盖默认设置，例如: bash run_inference.sh --prompt 'your prompt' --num_images 4"

# 3. 运行推理
# "$@" 将脚本接收到的所有参数传递给 python 脚本
python src/inference.py "$@"
