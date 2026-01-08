import os
import json
import argparse

# 设置图片扩展名
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

def main():
    parser = argparse.ArgumentParser(description="自动为 dataset 目录下的图片生成 metadata.jsonl 模板")
    parser.add_argument("--dataset_dir", type=str, default="./dataset", help="数据集目录路径")
    parser.add_argument("--trigger_word", type=str, default="Tibetan urine diagnosis", help="预填充的触发词")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    metadata_path = os.path.join(dataset_dir, "metadata.jsonl")
    
    # 检查目录是否存在
    if not os.path.exists(dataset_dir):
        print(f"错误: 目录 {dataset_dir} 不存在。请先创建并放入图片。")
        return

    # 获取所有图片文件
    image_files = [f for f in os.listdir(dataset_dir) if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
    image_files.sort()

    if not image_files:
        print(f"警告: 在 {dataset_dir} 中没有找到图片文件。")
        return

    print(f"找到 {len(image_files)} 张图片。正在生成 metadata.jsonl...")

    # 写入 metadata.jsonl
    with open(metadata_path, 'w', encoding='utf-8') as f:
        for img_file in image_files:
            # 构造基础 prompt: 触发词 + 文件名作为临时描述（方便用户后续修改）
            # 用户需要在生成后手动编辑描述部分
            prompt = f"{args.trigger_word}, " 
            
            entry = {
                "file_name": img_file,
                "text": prompt
            }
            f.write(json.dumps(entry) + "\n")

    print(f"成功！已在 {metadata_path} 生成元数据文件。")
    print("请务必打开该文件，补充每张图片的详细描述！")
    print("示例格式: {\"file_name\": \"001.jpg\", \"text\": \"Tibetan urine diagnosis, yellow liquid, bubbles...\"}")

if __name__ == "__main__":
    main()
