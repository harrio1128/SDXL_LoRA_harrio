import argparse
import os
from diffusers import StableDiffusionXLPipeline
import torch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", default="./models/sd_xl_base_1.0.safetensors")
    parser.add_argument("--dump_path", default="./models/sdxl-base-1.0")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint_path):
        print(f"Error: Checkpoint not found at {args.checkpoint_path}")
        return

    print(f"Loading from {args.checkpoint_path}...")
    
    # 使用 from_single_file 加载
    # 如果指定了本地配置路径，将优先使用
    # 注意：这需要安装 omegaconf
    try:
        # 如果用户已经准备好了 original_config_file（通常是 v1-inference.yaml 或类似的 SDXL yaml）
        # 这里我们假设用户可能没有 yaml，而是希望脚本自动转换
        # 但是由于无法联网，diffusers 无法下载默认的 config.json
        # 因此，我们需要用户手动提供 config 文件，或者我们尝试构造一个极其精简的加载方式
        
        # 更好的方式是：让用户下载 diffusers 格式的 config 文件夹结构（不含权重），然后我们只填充权重
        # 或者，最简单的：用户提供 SDXL 的原始 yaml 配置文件（v1-inference.yaml 的 SDXL 版本）
        
        # 鉴于用户希望手动下载，我们提供一个选项：指定配置文件路径
        # 但 StableDiffusionXLPipeline.from_single_file 内部还是会尝试联网获取调度器配置等
        
        # 修正策略：我们不再依赖 automatic download。
        # 我们指导用户下载一个名为 "config_files" 的文件夹，里面放必要的 json
        
        # 鉴于 offline 模式下 diffusers 仍然尝试加载 CLIP tokenizer 导致联网检查失败
        # 我们使用更底层的 convert 脚本逻辑，直接转换而不实例化 pipeline
        # 但这需要调用 diffusers 内部私有 API 或使用 diffusers 提供的独立脚本
        # 
        # 替代方案：手动构建 pipeline 组件
        # 但这太复杂。
        
        # 再次尝试：设置 TRANSFORMERS_OFFLINE=1 环境变量
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        
        pipe = StableDiffusionXLPipeline.from_single_file(
            args.checkpoint_path,
            original_config="./models/sd_xl_base_1.0.yaml" if os.path.exists("./models/sd_xl_base_1.0.yaml") else None,
            torch_dtype=torch.float32,
            use_safetensors=True,
            local_files_only=True, # 强制不联网
            load_safety_checker=False # 禁用安全检查器以减少依赖
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\n=== 转换失败指南 ===")
        print("由于无法连接 HuggingFace，您需要手动下载 SDXL 的配置文件。")
        print("请参考我刚才回复您的【手动下载指南】，下载必要文件并放置在正确位置。")
        return

    print(f"Saving to {args.dump_path}...")
    pipe.save_pretrained(args.dump_path)
    print("Done!")

if __name__ == "__main__":
    main()
