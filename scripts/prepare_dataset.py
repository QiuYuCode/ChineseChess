#!/usr/bin/env python3
"""
数据集准备脚本 - 将增强后的图片组织成YOLO标准目录结构

YOLO 数据集结构:
datasets/
└── xiangqi_yolo/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── dataset.yaml
"""

import shutil
import random
from pathlib import Path
import argparse
import yaml
from tqdm import tqdm


# 棋子类别映射 (14类)
PIECE_CLASSES = {
    # 红方 (0-6)
    "red_shuai": 0,   # 红帅
    "red_shi": 1,     # 红仕
    "red_xiang": 2,   # 红相
    "red_che": 3,     # 红车
    "red_ma": 4,      # 红马
    "red_pao": 5,     # 红炮
    "red_bing": 6,    # 红兵
    # 黑方 (7-13)
    "black_jiang": 7,  # 黑将
    "black_shi": 8,    # 黑士
    "black_xiang": 9,  # 黑象
    "black_che": 10,   # 黑车
    "black_ma": 11,    # 黑马
    "black_pao": 12,   # 黑炮
    "black_zu": 13,    # 黑卒
}

# 类别名称（中英文）
CLASS_NAMES = {
    0: "red_shuai",    # 红帅
    1: "red_shi",      # 红仕
    2: "red_xiang",    # 红相
    3: "red_che",      # 红车
    4: "red_ma",       # 红马
    5: "red_pao",      # 红炮
    6: "red_bing",     # 红兵
    7: "black_jiang",  # 黑将
    8: "black_shi",    # 黑士
    9: "black_xiang",  # 黑象
    10: "black_che",   # 黑车
    11: "black_ma",    # 黑马
    12: "black_pao",   # 黑炮
    13: "black_zu",    # 黑卒
}


def get_class_id_from_path(image_path: Path) -> int:
    """从图片路径获取类别ID"""
    # 父目录名即为类别名
    class_name = image_path.parent.name
    if class_name in PIECE_CLASSES:
        return PIECE_CLASSES[class_name]
    raise ValueError(f"未知类别: {class_name}")


def create_yolo_structure(output_dir: Path):
    """创建YOLO标准目录结构"""
    dirs = [
        output_dir / "images" / "train",
        output_dir / "images" / "val",
        output_dir / "labels" / "train",
        output_dir / "labels" / "val",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    
    return dirs


def split_dataset(
    augmented_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    seed: int = 42
):
    """
    将增强后的数据集划分为训练集和验证集
    
    Args:
        augmented_dir: 增强数据目录
        output_dir: 输出目录
        train_ratio: 训练集比例
        seed: 随机种子
    """
    random.seed(seed)
    
    # 创建目录结构
    create_yolo_structure(output_dir)
    
    # 收集所有图片，按类别分组
    images_by_class = {}
    
    for class_dir in augmented_dir.iterdir():
        if not class_dir.is_dir():
            continue
        
        class_name = class_dir.name
        if class_name not in PIECE_CLASSES:
            print(f"跳过未知类别目录: {class_name}")
            continue
        
        images = list(class_dir.glob("*.jpg"))
        images.extend(class_dir.glob("*.png"))
        
        if images:
            images_by_class[class_name] = images
    
    stats = {"train": {}, "val": {}}
    
    print(f"划分数据集 (训练集 {train_ratio*100:.0f}% / 验证集 {(1-train_ratio)*100:.0f}%)")
    
    for class_name, images in tqdm(images_by_class.items(), desc="划分中"):
        class_id = PIECE_CLASSES[class_name]
        
        # 随机打乱
        random.shuffle(images)
        
        # 划分
        split_idx = int(len(images) * train_ratio)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # 复制文件并创建标签
        for split, split_images in [("train", train_images), ("val", val_images)]:
            for img_path in split_images:
                # 复制图片
                dest_img = output_dir / "images" / split / img_path.name
                shutil.copy2(img_path, dest_img)
                
                # 创建标签文件（假设物体在图像中心，占据图像的一定比例）
                # YOLO格式: class_id x_center y_center width height (归一化)
                # 这里假设棋子大约在图像中心，占图像宽高的50%
                # 实际使用时需要用标注工具重新标注
                label_path = output_dir / "labels" / split / (img_path.stem + ".txt")
                
                # 创建占位标签（需要后续手动标注替换）
                with open(label_path, "w") as f:
                    # 假设棋子在中心，占据图像约40%的区域
                    # 格式: class_id x_center y_center width height
                    f.write(f"{class_id} 0.5 0.5 0.4 0.4\n")
            
            stats[split][class_name] = len(split_images)
    
    return stats


def create_dataset_yaml(output_dir: Path, dataset_name: str = "xiangqi"):
    """创建数据集配置文件"""
    yaml_content = {
        "path": str(output_dir.absolute()),
        "train": "images/train",
        "val": "images/val",
        "test": "",  # 可选
        
        # 类别数量
        "nc": len(PIECE_CLASSES),
        
        # 类别名称
        "names": {v: k for k, v in PIECE_CLASSES.items()}
    }
    
    yaml_path = output_dir / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)
    
    return yaml_path


def print_stats(stats: dict, output_dir: Path):
    """打印统计信息"""
    print("\n" + "=" * 60)
    print("数据集划分完成")
    print("=" * 60)
    
    print(f"\n输出目录: {output_dir}")
    
    for split in ["train", "val"]:
        print(f"\n{split.upper()}集:")
        total = 0
        for class_name in sorted(stats[split].keys()):
            count = stats[split][class_name]
            class_id = PIECE_CLASSES[class_name]
            print(f"  [{class_id:2}] {class_name}: {count} 张")
            total += count
        print(f"  小计: {total} 张")
    
    print("\n" + "=" * 60)
    print("注意事项:")
    print("=" * 60)
    print("1. 当前标签文件为占位标签，假设物体在图像中心")
    print("2. 请使用标注工具(如LabelImg)重新标注真实边界框")
    print("3. 标注完成后即可用于YOLO训练")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="准备YOLO数据集")
    parser.add_argument(
        "--augmented", "-a",
        type=str,
        default="datasets/augmented",
        help="增强数据目录"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="datasets/xiangqi_yolo",
        help="YOLO数据集输出目录"
    )
    parser.add_argument(
        "--train-ratio", "-r",
        type=float,
        default=0.8,
        help="训练集比例"
    )
    parser.add_argument(
        "--resolutions",
        nargs="+",
        default=["640_480", "1280_720"],
        help="要处理的分辨率"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    
    args = parser.parse_args()
    
    project_root = Path(__file__).parent.parent
    augmented_root = project_root / args.augmented
    
    print("=" * 60)
    print("中国象棋数据集 - YOLO格式准备")
    print("=" * 60)
    
    all_stats = {"train": {}, "val": {}}
    
    for resolution in args.resolutions:
        augmented_dir = augmented_root / resolution
        if not augmented_dir.exists():
            print(f"跳过不存在的目录: {augmented_dir}")
            continue
        
        output_dir = project_root / args.output / resolution
        
        print(f"\n处理分辨率: {resolution}")
        print(f"输入: {augmented_dir}")
        print(f"输出: {output_dir}")
        
        stats = split_dataset(
            augmented_dir,
            output_dir,
            args.train_ratio,
            args.seed
        )
        
        # 创建数据集配置文件
        yaml_path = create_dataset_yaml(output_dir)
        print(f"配置文件: {yaml_path}")
        
        # 合并统计
        for split in ["train", "val"]:
            for class_name, count in stats[split].items():
                all_stats[split][class_name] = all_stats[split].get(class_name, 0) + count
        
        print_stats(stats, output_dir)
    
    # 打印总体统计
    if len(args.resolutions) > 1:
        print("\n" + "=" * 60)
        print("总体统计")
        print("=" * 60)
        for split in ["train", "val"]:
            total = sum(all_stats[split].values())
            print(f"{split.upper()}: {total} 张")


if __name__ == "__main__":
    main()

