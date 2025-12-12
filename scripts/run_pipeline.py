#!/usr/bin/env python3
"""
完整数据处理流水线 - 一键执行数据增强和数据集准备
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str], description: str):
    """运行命令并打印输出"""
    print(f"\n{'='*60}")
    print(f"执行: {description}")
    print(f"命令: {' '.join(cmd)}")
    print("=" * 60)
    
    result = subprocess.run(cmd, capture_output=False)
    
    if result.returncode != 0:
        print(f"错误: {description} 失败")
        sys.exit(result.returncode)
    
    return result


def main():
    script_dir = Path(__file__).parent
    
    print("=" * 60)
    print("中国象棋数据集处理流水线")
    print("=" * 60)
    
    # 步骤1: 数据增强
    run_command(
        [sys.executable, str(script_dir / "augment_data.py")],
        "数据增强 (旋转 + 亮度调整)"
    )
    
    # 步骤2: 准备YOLO数据集
    run_command(
        [sys.executable, str(script_dir / "prepare_dataset.py")],
        "准备YOLO数据集结构"
    )
    
    print("\n" + "=" * 60)
    print("流水线执行完成!")
    print("=" * 60)
    print("\n后续步骤:")
    print("1. 使用标注工具(LabelImg等)重新标注边界框")
    print("2. 用生成的dataset.yaml配置YOLO训练")
    print("3. 运行: python train.py --data datasets/xiangqi_yolo/640_480/dataset.yaml")


if __name__ == "__main__":
    main()

