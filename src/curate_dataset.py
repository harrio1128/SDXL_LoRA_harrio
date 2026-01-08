import os
import csv
import shutil

# ================= 配置区域 =================

# 项目根目录 (根据当前环境自动获取或手动指定)
PROJECT_ROOT = "/home/yhzhang/20260105_SDXL_LoRA"

# 源文件配置
# generated_images_log.csv 的位置
SOURCE_CSV_PATH = os.path.join(PROJECT_ROOT, "outputs/images/generated_images_log.csv")
# 图片的基础目录 (因为 CSV 中记录的是 "images/xxx.png"，而实际图片在 outputs/images/xxx.png)
# 所以这里的基础目录应该是 outputs，这样 os.path.join("outputs", "images/xxx.png") 才是有效路径
SOURCE_IMAGE_ROOT = os.path.join(PROJECT_ROOT, "outputs")

# 目标输出配置
TARGET_DIR = os.path.join(PROJECT_ROOT, "outputs_dataset")
TARGET_CSV_PATH = os.path.join(TARGET_DIR, "pairs.csv")

# 过滤词列表 (Filter Words)
# 在迁移到 pairs.csv 时，text 字段中包含以下词组的部分将被移除
# 建议填写不需要进入训练集的提示词，如质量词、风格词等
FILTER_WORDS = [
    "Tibetan urine diagnosis",
    "High Resolution",
    "Best quality",
    "White Background",
    # 您可以在此处添加更多过滤词
]

# ===========================================

def clean_text(text, filter_words):
    """
    清洗文本：按逗号分隔，移除匹配过滤词的部分，然后重新拼接。
    """
    if not text:
        return ""
        
    # 按逗号拆分，去除首尾空格
    parts = [p.strip() for p in text.split(',')]
    cleaned_parts = []
    
    # 预处理过滤词 (转小写以便不区分大小写比较)
    filter_words_lower = [fw.lower() for fw in filter_words]
    
    for part in parts:
        if not part:
            continue
            
        # 检查当前部分是否包含在过滤词中 (完全匹配或包含)
        # 这里采用宽松匹配：如果 part 等于某个过滤词(不区分大小写)，则移除
        should_remove = False
        if part.lower() in filter_words_lower:
            should_remove = True
            
        if not should_remove:
            cleaned_parts.append(part)
    
    # 重新拼接
    return ", ".join(cleaned_parts)

def main():
    print(">>> 开始执行数据集提取与清洗脚本...")
    
    # 1. 创建目标目录
    if not os.path.exists(TARGET_DIR):
        os.makedirs(TARGET_DIR)
        print(f"已创建目标目录: {TARGET_DIR}")
    else:
        print(f"目标目录已存在: {TARGET_DIR}")

    # 2. 检查源 CSV
    if not os.path.exists(SOURCE_CSV_PATH):
        print(f"错误: 找不到源 CSV 文件: {SOURCE_CSV_PATH}")
        return

    # 3. 读取源数据并处理
    valid_count = 0
    new_entries = []
    
    # 读取源 CSV
    try:
        with open(SOURCE_CSV_PATH, 'r', encoding='utf-8') as f_src:
            reader = csv.DictReader(f_src)
            rows = list(reader)
            print(f"源 CSV 中共发现 {len(rows)} 条记录。")
            
            for row in rows:
                src_rel_path = row.get('image')
                text_content = row.get('text', '')
                
                if not src_rel_path:
                    continue
                
                # 构建完整的源图片路径
                # 假设 src_rel_path 是 "images/filename.png"
                # SOURCE_IMAGE_ROOT 是 ".../outputs"
                # 拼接后: ".../outputs/images/filename.png"
                full_src_path = os.path.join(SOURCE_IMAGE_ROOT, src_rel_path)
                
                # 检查图片是否存在
                if os.path.exists(full_src_path):
                    # 准备目标路径
                    filename = os.path.basename(full_src_path)
                    full_dst_path = os.path.join(TARGET_DIR, filename)
                    
                    # 复制图片 (如果目标已存在同名文件则覆盖)
                    shutil.copy2(full_src_path, full_dst_path)
                    
                    # 清洗文本
                    cleaned_text = clean_text(text_content, FILTER_WORDS)
                    
                    # 收集数据
                    new_entries.append({
                        'image': filename,
                        'text': cleaned_text
                    })
                    
                    valid_count += 1
                else:
                    # 仅在调试时打印，避免刷屏
                    pass
                    
    except Exception as e:
        print(f"读取或处理过程中发生错误: {e}")
        return

    # 4. 写入目标 CSV (追加模式)
    if new_entries:
        file_exists = os.path.exists(TARGET_CSV_PATH)
        mode = 'a' if file_exists else 'w'
        
        try:
            with open(TARGET_CSV_PATH, mode, newline='', encoding='utf-8') as f_dst:
                fieldnames = ['image', 'text']
                writer = csv.DictWriter(f_dst, fieldnames=fieldnames)
                
                if not file_exists:
                    writer.writeheader()
                
                for entry in new_entries:
                    writer.writerow(entry)
                    
            print(f"成功处理并复制了 {valid_count} 张图片。")
            print(f"数据已追加到: {TARGET_CSV_PATH}")
            
        except Exception as e:
            print(f"写入目标 CSV 失败: {e}")
    else:
        print("未找到有效的图片文件，没有执行任何复制操作。")

if __name__ == "__main__":
    main()
