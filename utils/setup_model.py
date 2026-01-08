import torch
from diffusers import UNet2DConditionModel, AutoencoderKL
import os

# 路径配置
checkpoint_path = "./models/sd_xl_base_1.0.safetensors"
original_config = "./models/sd_xl_base_1.0.yaml"
dump_path = "./models/sdxl-base-1.0"

def extract_and_save():
    if not os.path.exists(checkpoint_path):
        print(f"错误: 找不到 {checkpoint_path}")
        return

    os.makedirs(dump_path, exist_ok=True)
    print(f"正在准备模型目录: {dump_path}")

    # 1. 提取 UNet
    unet_path = os.path.join(dump_path, "unet")
    if not os.path.exists(unet_path):
        print("正在提取 UNet (这可能需要几分钟)...")
        try:
            unet = UNet2DConditionModel.from_single_file(
                checkpoint_path, 
                original_config=original_config,
                subfolder="unet",
                torch_dtype=torch.float16
            )
            unet.save_pretrained(unet_path)
            print("UNet 提取成功！")
        except Exception as e:
            print(f"UNet 提取失败: {e}")
    else:
        print("UNet 已存在，跳过。")

    # 2. 提取 VAE
    vae_path = os.path.join(dump_path, "vae")
    if not os.path.exists(vae_path):
        print("正在提取 VAE...")
        try:
            vae = AutoencoderKL.from_single_file(
                checkpoint_path, 
                original_config=original_config,
                subfolder="vae",
                torch_dtype=torch.float16
            )
            vae.save_pretrained(vae_path)
            print("VAE 提取成功！")
        except Exception as e:
            print(f"VAE 提取失败: {e}")
    else:
        print("VAE 已存在，跳过。")

    # 3. 创建其他目录并生成说明
    dirs_to_create = [
        "tokenizer", 
        "tokenizer_2", 
        "text_encoder", 
        "text_encoder_2", 
        "scheduler"
    ]
    
    missing_files_info = """
由于离线环境限制，无法自动下载以下配置文件。
请您手动下载这些文件（JSON/TXT格式，很小），并放入对应的文件夹中：

1. tokenizer/
   - vocab.json
   - merges.txt
   - tokenizer_config.json
   - special_tokens_map.json (可选)
   (来源: openai/clip-vit-large-patch14)

2. tokenizer_2/
   - vocab.json
   - merges.txt
   - tokenizer_config.json
   - special_tokens_map.json (可选)
   (来源: laion/CLIP-ViT-bigG-14-laion2B-39B-b160k)

3. text_encoder/
   - config.json
   (来源: openai/clip-vit-large-patch14)
   *注意: 这里的权重模型 model.safetensors 本应从原文件提取，但由于缺少 config 无法提取。
   如果您能下载到 model.safetensors (CLIP-L) 最好，否则我们需要想办法从 sd_xl_base_1.0.safetensors 提取权重并手动加载 config。

4. text_encoder_2/
   - config.json
   (来源: laion/CLIP-ViT-bigG-14-laion2B-39B-b160k)
   *同上，缺少 model.safetensors。

5. scheduler/
   - scheduler_config.json
   (来源: stabilityai/stable-diffusion-xl-base-1.0)
"""

    for d in dirs_to_create:
        path = os.path.join(dump_path, d)
        os.makedirs(path, exist_ok=True)
    
    readme_path = os.path.join(dump_path, "MISSING_FILES.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(missing_files_info)
    
    print("\n=== 部分提取完成 ===")
    print(f"请查看 {readme_path} 了解还需要哪些文件。")

if __name__ == "__main__":
    extract_and_save()
