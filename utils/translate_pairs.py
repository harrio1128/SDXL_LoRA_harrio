import csv
import os

def main():
    base_dir = "/home/yhzhang/20260105_SDXL_LoRA/dataset/train"
    labels_cn_path = os.path.join(base_dir, "labels.txt")
    labels_en_path = os.path.join(base_dir, "labels_en.txt")
    pairs_csv_path = os.path.join(base_dir, "pairs.csv")
    
    # 1. 读取标签映射
    mapping = {}
    try:
        with open(labels_cn_path, 'r', encoding='utf-8') as f_cn, \
             open(labels_en_path, 'r', encoding='utf-8') as f_en:
            
            cn_lines = [line.strip() for line in f_cn if line.strip()]
            en_lines = [line.strip() for line in f_en if line.strip()]
            
            if len(cn_lines) != len(en_lines):
                print(f"错误: 中文标签 ({len(cn_lines)}) 与英文标签 ({len(en_lines)}) 行数不一致！")
                return

            for cn, en in zip(cn_lines, en_lines):
                mapping[cn] = en
                
    except FileNotFoundError as e:
        print(f"错误: 找不到标签文件: {e}")
        return

    print("标签映射加载完成:")
    for k, v in mapping.items():
        print(f"  '{k}' -> '{v}'")

    # 2. 处理 CSV
    updated_rows = []
    replaced_count = 0
    
    try:
        with open(pairs_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            
            for row in reader:
                original_text = row['text'].strip()
                
                # 尝试完全匹配
                if original_text in mapping:
                    row['text'] = mapping[original_text]
                    replaced_count += 1
                else:
                    # 如果不是完全匹配，尝试查找是否包含（虽然根据用户描述应该是完全匹配）
                    # 考虑到用户之前的 csv 比较复杂，这里做一个简单的容错：
                    # 如果 text 仅仅是 label，则替换。如果包含，则可能需要更复杂的逻辑。
                    # 根据用户最新的 labels.txt 和 pairs.csv 样本，看起来是完全匹配的。
                    # 如果找不到映射，打印警告
                    print(f"警告: 未找到对应的英文翻译: '{original_text}'")
                
                updated_rows.append(row)
                
    except FileNotFoundError:
        print(f"错误: 找不到 CSV 文件 {pairs_csv_path}")
        return

    # 3. 写回 CSV
    with open(pairs_csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)

    print(f"\n成功更新 {pairs_csv_path}")
    print(f"共处理 {len(updated_rows)} 行，替换了 {replaced_count} 行。")

if __name__ == "__main__":
    main()
