import torch
from diffusers import StableDiffusionXLPipeline, AutoencoderKL
import argparse
import os
import csv
import datetime

def main():
    parser = argparse.ArgumentParser(description="使用微调后的 SDXL LoRA 生成图片")
    # 模型路径
    parser.add_argument("--base_model_path", type=str, default="./models/sdxl-base-1.0", help="SDXL Base 模型路径 (Diffusers 格式)")
    parser.add_argument("--lora_path", type=str, default="./sdxl-lora-output/pytorch_lora_weights.safetensors", help="微调生成的 LoRA 权重文件路径")
    
    # 生成参数
    parser.add_argument("--prompt", type=str, default="Tibetan urine diagnosis, Reddish or pinkish urine", help="提示词 (记得包含触发词)")
    parser.add_argument("--negative_prompt", type=str, default="blurry, low quality, distortion, watermark, text", help="负面提示词")
    parser.add_argument("--num_inference_steps", type=int, default=30, help="推理步数")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="文本引导系数")
    parser.add_argument("--num_images", type=int, default=1, help="生成图片数量")
    parser.add_argument("--seed", type=int, default=-1, help="随机种子 (-1 为随机)")
    
    # 输出
    parser.add_argument("--output_dir", type=str, default="./outputs", help="图片保存目录")
    
    args = parser.parse_args()

    # 1. 检查环境与设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在使用设备: {device}")
    
    if device == "cpu":
        print("警告: 使用 CPU 进行 SDXL 推理会非常慢 (可能需要几十分钟一张)。建议使用 GPU。")

    # 2. 加载基础模型
    print(f"正在加载基础模型: {args.base_model_path} ...")
    # 为了节省显存，使用 fp16
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    try:
        # 如果有 VAE，可以单独加载以改善显存或效果，这里使用默认
        pipe = StableDiffusionXLPipeline.from_pretrained(
            args.base_model_path,
            torch_dtype=dtype,
            use_safetensors=True,
            variant="fp16" if device == "cuda" else None 
        )
    except Exception as e:
        print(f"加载模型出错: {e}")
        print("尝试不使用 variant='fp16' 加载...")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            args.base_model_path,
            torch_dtype=dtype,
            use_safetensors=True
        )

    pipe.to(device)

    # 3. 加载 LoRA 权重
    print(f"正在加载 LoRA: {args.lora_path} ...")
    if os.path.exists(args.lora_path):
        # 当 lora_path 是具体的文件路径时 (如 .safetensors)，
        # load_lora_weights 的第一个参数应该是文件所在的目录，
        # 并且需要通过 weight_name 参数指定具体的文件名。
        
        if os.path.isfile(args.lora_path):
            lora_dir = os.path.dirname(args.lora_path)
            lora_filename = os.path.basename(args.lora_path)
            pipe.load_lora_weights(lora_dir, weight_name=lora_filename)
        else:
            # 如果是目录
            pipe.load_lora_weights(args.lora_path)
    else:
        print(f"警告: LoRA 文件 {args.lora_path} 不存在！将只使用基础模型生成。")

    # 4. 生成图片
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"开始生成 {args.num_images} 张图片...")
    print(f"Prompt: {args.prompt}")
    
    for i in range(args.num_images):
        seed = args.seed if args.seed != -1 else torch.randint(0, 2**32, (1,)).item()
        generator = torch.Generator(device=device).manual_seed(seed)
        
        image = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator
        ).images[0]
        
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(args.output_dir, f"output_{timestamp_str}_{seed}_{i}.png")
        image.save(save_path)
        print(f"图片已保存: {save_path}")

        # 记录到 CSV
        csv_path = os.path.join(args.output_dir, "generated_images_log.csv")
        file_exists = os.path.isfile(csv_path)
        
        try:
            # 计算相对于 outputs 目录的路径
            # 假设 args.output_dir 是 outputs 的子目录或本身就是 outputs
            # 如果 save_path 是 ./outputs/foo.png -> foo.png
            # 如果 save_path 是 ./outputs/sub/foo.png -> sub/foo.png
            try:
                # 尝试相对于 'outputs' 目录获取路径
                # 找到 output_dir 路径中 'outputs' 的位置，作为基准
                # 这里简单处理：如果 output_dir 包含 outputs，则取 outputs 之后的部分 +文件名
                # 或者直接尝试 relpath(save_path, './outputs')
                # 为了稳健，我们使用 relpath，并假设当前工作目录包含 outputs 文件夹
                rel_path = os.path.relpath(save_path, "./outputs")
            except ValueError:
                # 如果无法计算相对路径（比如路径不在 outputs 下），则使用 basename
                rel_path = os.path.basename(save_path)

            with open(csv_path, mode="a", newline="", encoding="utf-8") as csv_file:
                fieldnames = ["image", "text", "negative_prompt", "timestamp", "num_inference_steps", "guidance_scale", "seed"]
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                
                if not file_exists:
                    writer.writeheader()
                
                writer.writerow({
                    "image": rel_path,
                    "text": args.prompt,
                    "negative_prompt": args.negative_prompt,
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "num_inference_steps": args.num_inference_steps,
                    "guidance_scale": args.guidance_scale,
                    "seed": seed
                })
        except Exception as e:
            print(f"写入 CSV 日志失败: {e}")

    print("生成完毕！")

if __name__ == "__main__":
    main()
