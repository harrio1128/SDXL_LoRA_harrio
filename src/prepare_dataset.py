import os
import csv
import shutil
import json
import argparse

def main():
    parser = argparse.ArgumentParser(description="整理数据集结构并生成 metadata.jsonl")
    parser.add_argument("--src_dir", type=str, default="./dataset/images_20251121_123900", help="原始图片目录")
    parser.add_argument("--csv_path", type=str, default="./dataset/images_20251121_123900/pairs.csv", help="pairs.csv 路径")
    parser.add_argument("--dest_dir", type=str, default="./dataset", help="目标数据集根目录")
    parser.add_argument("--trigger_word", type=str, default="Tibetan urine diagnosis", help="微调触发词")
    args = parser.parse_args()

    src_dir = args.src_dir
    csv_path = args.csv_path
    dest_dir = args.dest_dir

    if not os.path.exists(csv_path):
        print(f"错误: 找不到 CSV 文件 {csv_path}")
        return

    # 读取 CSV
    print(f"正在读取 {csv_path}...")
    metadata_entries = []
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 原始 CSV 中 image 路径可能是相对路径 "images_20251121_123900/xxx.jpg"
                # 我们需要提取文件名
                orig_rel_path = row['image']
                orig_filename = os.path.basename(orig_rel_path)
                
                # 原始中文描述
                orig_text = row['text']
                
                # 构造源文件完整路径
                # 假设 pairs.csv 和图片在同一层级，或者按照 CSV 里的相对路径
                # 这里根据用户描述，图片似乎就在 images_20251121_123900 下
                # 如果 csv 里的路径包含文件夹名，我们需要适配一下
                
                # 尝试直接在 src_dir 找
                src_file_path = os.path.join(src_dir, orig_filename)
                
                # 如果找不到，尝试从 pairs.csv 所在的目录找（有时候文件名本身不带路径）
                if not os.path.exists(src_file_path):
                    # 尝试 pairs.csv 同级目录
                    csv_dir = os.path.dirname(csv_path)
                    src_file_path = os.path.join(csv_dir, orig_filename)

                if not os.path.exists(src_file_path):
                    print(f"警告: 找不到文件 {src_file_path} (原始路径: {orig_rel_path})，跳过。")
                    continue
                
                # 移动/复制文件到 dest_dir
                # 为了保持文件名简洁，我们可以重命名，也可以保持哈希名
                # 这里保持原名
                dest_file_path = os.path.join(dest_dir, orig_filename)
                
                # 只有当源和目标不一样时才复制
                if os.path.abspath(src_file_path) != os.path.abspath(dest_file_path):
                    shutil.copy2(src_file_path, dest_file_path)
                
                # 构造新的 prompt
                # 格式: 触发词 + 原始中文描述 (SDXL 对中文支持尚可，但英文更佳。如果需要，用户后续可批量翻译)
                # 这里直接使用: Trigger Word, [Chinese Description]
                new_prompt = f"{args.trigger_word}, {orig_text}"
                
                metadata_entries.append({
                    "file_name": orig_filename,
                    "text": new_prompt
                })
                
    except Exception as e:
        print(f"读取 CSV 出错: {e}")
        return

    # 写入 metadata.jsonl
    metadata_path = os.path.join(dest_dir, "metadata.jsonl")
    print(f"正在写入 {metadata_path}，共 {len(metadata_entries)} 条数据...")
    
    with open(metadata_path, 'w', encoding='utf-8') as f:
        for entry in metadata_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("完成！数据集已重组。")
    print(f"图片已复制到: {dest_dir}")
    print(f"索引文件: {metadata_path}")
    print("建议：虽然 SDXL 理解中文，但为了最佳效果，建议您抽空将 metadata.jsonl 中的中文描述翻译为英文。")

if __name__ == "__main__":
    main()
