#!/usr/bin/env python3
"""
数据增强脚本 - 对象棋棋子图片进行旋转和亮度调整
生成用于YOLO训练的增强数据集
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse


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

# 文件名拼写修正映射
FILENAME_FIXES = {
    "balck_shi": "black_shi",
    "balck_jiang": "black_jiang",
}


def get_class_from_filename(filename: str) -> tuple[str, int]:
    """从文件名获取类别名称和ID"""
    stem = Path(filename).stem
    
    # 修正拼写错误
    if stem in FILENAME_FIXES:
        stem = FILENAME_FIXES[stem]
    
    if stem in PIECE_CLASSES:
        return stem, PIECE_CLASSES[stem]
    
    raise ValueError(f"未知的棋子类型: {filename}")


def find_piece_region(image: np.ndarray) -> tuple[int, int, int]:
    """
    检测棋子区域（白色棋子在深色背景上）
    
    Returns:
        (cx, cy, radius) 棋子中心坐标和半径
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 棋子是白色的，使用高阈值找到白色区域
    # 尝试多个阈值，从高到低
    for thresh in [150, 120, 100, 80]:
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        
        # 形态学操作：去除噪点，填充孔洞
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # 找轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            continue
        
        # 找最大的圆形轮廓
        best_contour = None
        best_circularity = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            # 跳过太小的轮廓
            if area < 100 or perimeter < 10:
                continue
            
            # 计算圆形度 (4π * area / perimeter²)，完美圆=1
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # 选择最圆的轮廓（circularity > 0.5 表示接近圆形）
            if circularity > 0.5 and circularity > best_circularity:
                best_circularity = circularity
                best_contour = contour
        
        if best_contour is not None:
            (cx, cy), radius = cv2.minEnclosingCircle(best_contour)
            # 确保半径合理（棋子大小应该在图像尺寸的5%-30%之间）
            min_r = min(h, w) * 0.05
            max_r = min(h, w) * 0.30
            if min_r < radius < max_r:
                return int(cx), int(cy), int(radius)
    
    # 备选：使用霍夫圆检测
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(h, w) // 2,
        param1=100,
        param2=30,
        minRadius=int(min(h, w) * 0.05),
        maxRadius=int(min(h, w) * 0.30)
    )
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        cx, cy, radius = circles[0][0]
        return int(cx), int(cy), int(radius)
    
    # 默认：返回图像中心
    return w // 2, h // 2, min(w, h) // 6


def rotate_piece_only(image: np.ndarray, angle: float) -> np.ndarray:
    """
    只旋转棋子区域，保持背景不变，无黑边
    
    Args:
        image: 输入图像
        angle: 旋转角度（度）
    
    Returns:
        旋转后的图像（无黑边）
    """
    if angle == 0:
        return image.copy()
    
    h, w = image.shape[:2]
    
    # 检测棋子区域
    cx, cy, radius = find_piece_region(image)
    
    # 扩展半径以确保完整覆盖棋子
    extended_radius = int(radius * 1.2)
    
    # 计算正方形ROI边界（确保在图像范围内）
    x1 = max(0, cx - extended_radius)
    y1 = max(0, cy - extended_radius)
    x2 = min(w, cx + extended_radius)
    y2 = min(h, cy + extended_radius)
    
    # 提取ROI和对应的背景
    roi = image[y1:y2, x1:x2].copy()
    roi_h, roi_w = roi.shape[:2]
    
    if roi_h == 0 or roi_w == 0:
        return image.copy()
    
    # ROI内的棋子中心
    roi_cx = cx - x1
    roi_cy = cy - y1
    
    # 提取背景（ROI区域的原始背景色，使用边缘像素估计）
    # 采样ROI边缘的像素作为背景色
    edge_pixels = []
    for i in range(roi_w):
        edge_pixels.append(roi[0, i])  # 上边
        edge_pixels.append(roi[roi_h-1, i])  # 下边
    for i in range(roi_h):
        edge_pixels.append(roi[i, 0])  # 左边
        edge_pixels.append(roi[i, roi_w-1])  # 右边
    bg_color = np.median(edge_pixels, axis=0).astype(np.uint8)
    
    # 创建圆形mask（棋子区域）
    mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.circle(mask, (roi_cx, roi_cy), radius + 5, 255, -1)
    
    # 创建背景图像
    background = np.full_like(roi, bg_color)
    
    # 旋转ROI（使用背景色填充边缘）
    rotation_matrix = cv2.getRotationMatrix2D((roi_cx, roi_cy), angle, 1.0)
    rotated_roi = cv2.warpAffine(
        roi, rotation_matrix, (roi_w, roi_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_color.tolist()
    )
    
    # 旋转mask
    rotated_mask = cv2.warpAffine(
        mask, rotation_matrix, (roi_w, roi_h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    
    # 创建平滑的mask边缘（抗锯齿）
    rotated_mask_blur = cv2.GaussianBlur(rotated_mask, (5, 5), 0)
    mask_3ch = cv2.merge([rotated_mask_blur, rotated_mask_blur, rotated_mask_blur])
    mask_norm = mask_3ch.astype(np.float32) / 255.0
    
    # 混合旋转后的棋子和背景
    blended_roi = (rotated_roi * mask_norm + background * (1 - mask_norm)).astype(np.uint8)
    
    # 创建输出图像
    result = image.copy()
    result[y1:y2, x1:x2] = blended_roi
    
    return result


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """
    旋转图像，只旋转棋子区域，无黑边
    
    Args:
        image: 输入图像
        angle: 旋转角度（度）
    
    Returns:
        旋转后的图像
    """
    return rotate_piece_only(image, angle)


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """
    调整图像亮度
    
    Args:
        image: 输入图像
        factor: 亮度因子 (>1 变亮, <1 变暗)
    
    Returns:
        调整后的图像
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv = hsv.astype(np.float32)
    
    # 调整V通道（亮度）
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def augment_single_image(
    image_path: Path,
    output_dir: Path,
    rotation_step: int = 5,
    brightness_factors: list[float] = None
) -> list[Path]:
    """
    对单个图像进行数据增强
    
    Args:
        image_path: 输入图像路径
        output_dir: 输出目录
        rotation_step: 旋转步长（度）
        brightness_factors: 亮度调整因子列表
    
    Returns:
        生成的图像路径列表
    """
    if brightness_factors is None:
        brightness_factors = [0.7, 0.85, 1.0, 1.15, 1.3]
    
    # 读取图像
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"警告: 无法读取图像 {image_path}")
        return []
    
    # 获取类别信息
    class_name, class_id = get_class_from_filename(image_path.name)
    
    # 创建输出子目录
    class_output_dir = output_dir / class_name
    class_output_dir.mkdir(parents=True, exist_ok=True)
    
    generated_files = []
    counter = 0
    
    # 生成旋转 + 亮度组合
    angles = range(0, 360, rotation_step)
    
    for angle in angles:
        rotated = rotate_image(image, angle)
        
        for bf in brightness_factors:
            augmented = adjust_brightness(rotated, bf)
            
            # 生成输出文件名
            output_name = f"{class_name}_{counter:04d}.jpg"
            output_path = class_output_dir / output_name
            
            cv2.imwrite(str(output_path), augmented)
            generated_files.append(output_path)
            counter += 1
    
    return generated_files


def augment_dataset(
    input_dir: Path,
    output_dir: Path,
    rotation_step: int = 5,
    brightness_factors: list[float] = None
) -> dict:
    """
    对整个数据集进行增强
    
    Args:
        input_dir: 输入目录（包含原始棋子图片）
        output_dir: 输出目录
        rotation_step: 旋转步长
        brightness_factors: 亮度调整因子
    
    Returns:
        统计信息字典
    """
    # 查找所有图片
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = [
        f for f in input_dir.iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"警告: 在 {input_dir} 中未找到图片文件")
        return {}
    
    print(f"找到 {len(image_files)} 个原始图片")
    
    stats = {}
    
    for image_path in tqdm(image_files, desc=f"处理 {input_dir.name}"):
        try:
            generated = augment_single_image(
                image_path,
                output_dir,
                rotation_step,
                brightness_factors
            )
            
            class_name, _ = get_class_from_filename(image_path.name)
            stats[class_name] = stats.get(class_name, 0) + len(generated)
            
        except ValueError as e:
            print(f"跳过: {e}")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="棋子图片数据增强")
    parser.add_argument(
        "--input", "-i",
        type=str,
        default="datasets/XiangQi",
        help="输入数据集根目录"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="datasets/augmented",
        help="输出目录"
    )
    parser.add_argument(
        "--rotation-step", "-r",
        type=int,
        default=5,
        help="旋转步长（度）"
    )
    parser.add_argument(
        "--resolutions",
        nargs="+",
        default=["640_480", "1280_720"],
        help="要处理的分辨率目录"
    )
    
    args = parser.parse_args()
    
    # 设置路径
    project_root = Path(__file__).parent.parent
    input_root = project_root / args.input
    output_root = project_root / args.output
    
    # 亮度调整因子
    brightness_factors = [0.7, 0.85, 1.0, 1.15, 1.3]
    
    print("=" * 60)
    print("中国象棋棋子数据增强")
    print("=" * 60)
    print(f"输入目录: {input_root}")
    print(f"输出目录: {output_root}")
    print(f"旋转步长: {args.rotation_step}°")
    print(f"亮度因子: {brightness_factors}")
    print(f"每个原始图片将生成: {360 // args.rotation_step * len(brightness_factors)} 张增强图片")
    print("=" * 60)
    
    total_stats = {}
    
    for resolution in args.resolutions:
        input_dir = input_root / resolution
        if not input_dir.exists():
            print(f"跳过不存在的目录: {input_dir}")
            continue
        
        output_dir = output_root / resolution
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n处理分辨率: {resolution}")
        stats = augment_dataset(
            input_dir,
            output_dir,
            args.rotation_step,
            brightness_factors
        )
        
        for class_name, count in stats.items():
            total_stats[class_name] = total_stats.get(class_name, 0) + count
    
    # 打印统计
    print("\n" + "=" * 60)
    print("增强结果统计:")
    print("=" * 60)
    for class_name, count in sorted(total_stats.items()):
        class_id = PIECE_CLASSES.get(class_name, "?")
        print(f"  [{class_id:2}] {class_name}: {count} 张")
    print(f"\n总计: {sum(total_stats.values())} 张增强图片")
    print("=" * 60)


if __name__ == "__main__":
    main()

