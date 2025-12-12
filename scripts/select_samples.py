#!/usr/bin/env python3
"""
样本筛选脚本 - 从增强数据集中筛选出具有代表性的样本
确保覆盖所有类别、不同角度、不同光照

输出目录结构:
├── train/
│   ├── class1/
│   └── class2/
├── val/
│   ├── class1/
│   └── class2/
└── test/
    ├── class1/
    └── class2/
"""

import shutil
import random
from pathlib import Path
import argparse
from collections import defaultdict


# 棋子类别
PIECE_CLASSES = {
    "red_shuai": 0, "red_shi": 1, "red_xiang": 2, "red_che": 3,
    "red_ma": 4, "red_pao": 5, "red_bing": 6,
    "black_jiang": 7, "black_shi": 8, "black_xiang": 9, "black_che": 10,
    "black_ma": 11, "black_pao": 12, "black_zu": 13,
}

# 增强参数（与augment_data.py一致）
ROTATION_STEP = 5  # 每5度一个角度
BRIGHTNESS_FACTORS = [0.7, 0.85, 1.0, 1.15, 1.3]  # 5种亮度


def parse_image_index(filename: str) -> tuple[int, int]:
    """
    从文件名解析角度和亮度索引
    文件名格式: class_name_XXXX.jpg
    XXXX = angle_index * len(brightness_factors) + brightness_index
    """
    stem = Path(filename).stem
    parts = stem.rsplit("_", 1)
    if len(parts) != 2:
        return 0, 0
    
    try:
        idx = int(parts[1])
        num_brightness = len(BRIGHTNESS_FACTORS)
        angle_idx = idx // num_brightness  # 角度索引 (0-71)
        brightness_idx = idx % num_brightness  # 亮度索引 (0-4)
        return angle_idx, brightness_idx
    except ValueError:
        return 0, 0


def get_angle_from_index(angle_idx: int) -> int:
    """从角度索引获取实际角度"""
    return angle_idx * ROTATION_STEP


def get_brightness_from_index(brightness_idx: int) -> float:
    """从亮度索引获取实际亮度因子"""
    return BRIGHTNESS_FACTORS[brightness_idx]


def select_representative_samples(
    source_dir: Path,
    target_count: int = 150,
    seed: int = 42
) -> dict[str, list[Path]]:
    """
    选择具有代表性的样本
    
    策略：
    1. 每个类别平均分配数量
    2. 在每个类别内，均匀覆盖不同角度和亮度
    """
    random.seed(seed)
    
    # 收集所有图片，按类别分组
    images_by_class = defaultdict(list)
    
    for class_dir in source_dir.iterdir():
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        if class_name not in PIECE_CLASSES:
            continue
        
        images = list(class_dir.glob("*.jpg"))
        images_by_class[class_name] = images
    
    num_classes = len(images_by_class)
    if num_classes == 0:
        print("未找到任何类别目录")
        return {}
    
    # 每个类别分配的数量
    per_class = target_count // num_classes
    remainder = target_count % num_classes
    
    print(f"总目标: {target_count} 张")
    print(f"类别数: {num_classes}")
    print(f"每类分配: {per_class} 张 (余数 {remainder} 分配给前几个类别)")
    
    selected = {}
    
    for idx, (class_name, images) in enumerate(sorted(images_by_class.items())):
        # 前几个类别多分配1张
        class_target = per_class + (1 if idx < remainder else 0)
        
        # 按角度和亮度分组
        by_angle_brightness = defaultdict(list)
        for img in images:
            angle_idx, brightness_idx = parse_image_index(img.name)
            by_angle_brightness[(angle_idx, brightness_idx)].append(img)
        
        # 策略：均匀选择不同的角度-亮度组合
        # 总共有 72 * 5 = 360 种组合，需要选择 class_target 种
        all_combinations = list(by_angle_brightness.keys())
        
        # 计算采样间隔，尽量均匀分布
        if class_target >= len(all_combinations):
            # 如果需要的数量超过组合数，每个组合都选
            selected_combos = all_combinations
        else:
            # 均匀采样
            # 优先覆盖不同角度，其次覆盖不同亮度
            selected_combos = []
            
            # 选择的角度数和亮度数
            num_angles = 72  # 0-355度，每5度
            num_brightness = 5
            
            # 计算需要多少个角度和亮度组合
            # 尽量让角度和亮度都有覆盖
            angles_to_select = min(class_target, num_angles)
            
            # 均匀选择角度
            angle_step = num_angles / angles_to_select
            selected_angles = [int(i * angle_step) for i in range(angles_to_select)]
            
            # 为每个选中的角度，轮流选择不同的亮度
            for i, angle_idx in enumerate(selected_angles):
                brightness_idx = i % num_brightness  # 轮流选择亮度
                if (angle_idx, brightness_idx) in by_angle_brightness:
                    selected_combos.append((angle_idx, brightness_idx))
                else:
                    # 如果该组合不存在，尝试其他亮度
                    for b in range(num_brightness):
                        if (angle_idx, b) in by_angle_brightness:
                            selected_combos.append((angle_idx, b))
                            break
            
            # 如果还不够，随机补充
            if len(selected_combos) < class_target:
                remaining = [c for c in all_combinations if c not in selected_combos]
                random.shuffle(remaining)
                selected_combos.extend(remaining[:class_target - len(selected_combos)])
        
        # 从每个选中的组合中随机选一张
        class_selected = []
        for combo in selected_combos[:class_target]:
            if combo in by_angle_brightness and by_angle_brightness[combo]:
                img = random.choice(by_angle_brightness[combo])
                class_selected.append(img)
        
        selected[class_name] = class_selected
    
    return selected


def split_samples(
    selected: dict[str, list[Path]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42
) -> tuple[dict, dict, dict]:
    """
    将样本划分为 train/val/test
    
    Args:
        selected: 按类别分组的样本
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        seed: 随机种子
    
    Returns:
        (train_samples, val_samples, test_samples)
    """
    random.seed(seed)
    
    train_samples = {}
    val_samples = {}
    test_samples = {}
    
    for class_name, images in selected.items():
        # 打乱顺序
        shuffled = images.copy()
        random.shuffle(shuffled)
        
        n = len(shuffled)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        train_samples[class_name] = shuffled[:train_end]
        val_samples[class_name] = shuffled[train_end:val_end]
        test_samples[class_name] = shuffled[val_end:]
    
    return train_samples, val_samples, test_samples


def copy_split_samples(
    samples: dict[str, list[Path]],
    output_dir: Path,
    split_name: str
) -> tuple[int, list[str]]:
    """
    复制样本到指定的split目录
    
    Args:
        samples: 按类别分组的样本
        output_dir: 输出根目录
        split_name: train/val/test
    
    Returns:
        (总数, 统计行列表)
    """
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    
    total = 0
    stats = []
    
    for class_name in sorted(samples.keys()):
        images = samples[class_name]
        if not images:
            continue
            
        class_id = PIECE_CLASSES[class_name]
        
        # 创建类别子目录: output/train/class_name/
        class_dir = split_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        # 统计覆盖情况
        angles = set()
        brightnesses = set()
        
        for img in images:
            # 复制文件
            dest = class_dir / img.name
            shutil.copy2(img, dest)
            
            # 统计
            angle_idx, brightness_idx = parse_image_index(img.name)
            angles.add(get_angle_from_index(angle_idx))
            brightnesses.add(get_brightness_from_index(brightness_idx))
        
        total += len(images)
        
        # 生成统计信息
        angle_range = f"{min(angles)}°-{max(angles)}°" if angles else "N/A"
        brightness_range = f"{min(brightnesses):.2f}-{max(brightnesses):.2f}" if brightnesses else "N/A"
        
        stats.append(f"| [{class_id:2}] {class_name} | {len(images)} | {angle_range} | {brightness_range} |")
        
        print(f"  [{class_id:2}] {class_name}: {len(images)} 张")
    
    return total, stats


def create_summary(
    output_dir: Path,
    train_stats: tuple[int, list],
    val_stats: tuple[int, list],
    test_stats: tuple[int, list]
):
    """生成统计文件"""
    lines = ["# 筛选样本统计\n\n"]
    lines.append(f"输出目录: `{output_dir}`\n\n")
    lines.append("## 目录结构\n\n")
    lines.append("```\n")
    lines.append("├── train/\n")
    lines.append("│   ├── red_shuai/\n")
    lines.append("│   ├── red_shi/\n")
    lines.append("│   └── ...\n")
    lines.append("├── val/\n")
    lines.append("│   └── ...\n")
    lines.append("└── test/\n")
    lines.append("    └── ...\n")
    lines.append("```\n\n")
    
    # 汇总表格
    lines.append("## 数据统计\n\n")
    lines.append("| 数据集 | 数量 |\n")
    lines.append("|--------|------|\n")
    lines.append(f"| train | {train_stats[0]} |\n")
    lines.append(f"| val | {val_stats[0]} |\n")
    lines.append(f"| test | {test_stats[0]} |\n")
    lines.append(f"| **总计** | **{train_stats[0] + val_stats[0] + test_stats[0]}** |\n\n")
    
    # 各split详细统计
    for split_name, stats in [("train", train_stats), ("val", val_stats), ("test", test_stats)]:
        if stats[0] > 0:
            lines.append(f"### {split_name.upper()} 集 ({stats[0]} 张)\n\n")
            lines.append("| 类别 | 数量 | 角度范围 | 亮度覆盖 |\n")
            lines.append("|------|------|----------|----------|\n")
            for stat_line in stats[1]:
                lines.append(stat_line + "\n")
            lines.append("\n")
    
    summary_path = output_dir / "README.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    
    return summary_path


def main():
    parser = argparse.ArgumentParser(description="筛选代表性样本")
    parser.add_argument(
        "--source", "-s",
        type=str,
        default="datasets/augmented/640_480",
        help="增强数据源目录"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="datasets/selected_samples",
        help="输出目录"
    )
    parser.add_argument(
        "--count", "-n",
        type=int,
        default=150,
        help="目标样本数量 (100-200)"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="训练集比例 (默认 0.7)"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="验证集比例 (默认 0.2)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    
    args = parser.parse_args()
    
    # 计算test比例
    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if test_ratio < 0:
        print("错误: train_ratio + val_ratio 不能超过 1.0")
        return
    
    project_root = Path(__file__).parent.parent
    source_dir = project_root / args.source
    output_dir = project_root / args.output
    
    print("=" * 60)
    print("中国象棋数据集 - 样本筛选")
    print("=" * 60)
    print(f"源目录: {source_dir}")
    print(f"输出目录: {output_dir}")
    print(f"目标数量: {args.count}")
    print(f"划分比例: train={args.train_ratio:.0%}, val={args.val_ratio:.0%}, test={test_ratio:.0%}")
    print("=" * 60)
    
    if not source_dir.exists():
        print(f"错误: 源目录不存在: {source_dir}")
        return
    
    # 清理旧数据
    if output_dir.exists():
        shutil.rmtree(output_dir)
    
    # 筛选样本
    print("\n正在筛选代表性样本...")
    selected = select_representative_samples(
        source_dir,
        target_count=args.count,
        seed=args.seed
    )
    
    if not selected:
        print("未找到可筛选的样本")
        return
    
    # 划分 train/val/test
    print("\n正在划分数据集...")
    train_samples, val_samples, test_samples = split_samples(
        selected,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed
    )
    
    # 复制文件
    print("\n复制 TRAIN 集...")
    train_stats = copy_split_samples(train_samples, output_dir, "train")
    
    print("\n复制 VAL 集...")
    val_stats = copy_split_samples(val_samples, output_dir, "val")
    
    print("\n复制 TEST 集...")
    test_stats = copy_split_samples(test_samples, output_dir, "test")
    
    # 生成统计文件
    summary_path = create_summary(output_dir, train_stats, val_stats, test_stats)
    
    total = train_stats[0] + val_stats[0] + test_stats[0]
    
    print("\n" + "=" * 60)
    print("筛选完成！")
    print("=" * 60)
    print(f"输出目录: {output_dir}")
    print(f"  ├── train/  ({train_stats[0]} 张)")
    print(f"  ├── val/    ({val_stats[0]} 张)")
    print(f"  └── test/   ({test_stats[0]} 张)")
    print(f"总计: {total} 张")
    print(f"统计文件: {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
