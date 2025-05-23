#!/bin/bash
set -euo pipefail  # 严格模式：任何错误立即终止脚本

# 参数校验
if [[ $# -ne 1 ]]; then
    echo "[ERROR] Incorrect usage detected!"
    echo "[INFO] Usage: $0 <input_path>"
    exit 1
fi

input_path="$1"
output_path=/host/deberta_files

[[ -d "$input_path" ]] || { echo "[ERROR] Invalid directory: $input_path"; exit 1; }

for file in "$input_path"/deberta_*.pt2; do
    # 提取文件名中的数字编号（如deberta_12.pt2 → 12）
    base_name=$(basename "$file" .pt2)
    num="${base_name##*_}"
    
    # 构建目标路径（如output_path/batch_12）
    target_dir="$output_path/batch_$num"
    if [[ -d "$target_dir" ]]; then
        echo "[INFO] Delete old path: $target_dir"
        rm -rf "$target_dir" || { echo "[ERROR] Delete old path failed"; exit 1; }
    fi

    mkdir -p "$target_dir" || { echo "[ERROR] Create directory failed: $target_dir"; exit 1; }

    # 复制文件到目标目录
    cp -v "$file" "$target_dir/" || { echo "[ERROR] Failed to copy $file to $target_dir"; exit 1; }

    # 解压文件并处理错误
    zip_file="$target_dir/$(basename "$file")"
    unzip "$zip_file" -d "$target_dir" || { echo "[ERROR] failed to unzip $zip_file"; exit 1; }
done

echo "[SUCCESS] All AOTI pt2 files have deployed to $output_path"