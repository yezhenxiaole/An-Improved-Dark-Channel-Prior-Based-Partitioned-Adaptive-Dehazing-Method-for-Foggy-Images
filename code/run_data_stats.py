# -*- coding: utf-8 -*-
"""
数据集统计脚本：体现数据整理工作。
对每个公开数据集输出：
    图像对数、图像尺寸分布、亮度均值/标准差、饱和度均值、天空区域占比分布。
结果保存为 csv 与统计摘要文本，供说明书实施例"数据整理"小节引用。

用法：
    python run_data_stats.py --dataset_root ../data/O-HAZE --dataset_name O-HAZE
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from explog import RunLogger
from dehaze.improved import multifeature_sky_mask
from dehaze.utils import imread_safe, find_dataset_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', required=True)
    parser.add_argument('--dataset_name', default=None)
    parser.add_argument('--output_dir', default='results')
    args = parser.parse_args()

    name = args.dataset_name or os.path.basename(os.path.normpath(args.dataset_root))
    os.makedirs(args.output_dir, exist_ok=True)
    pairs = find_dataset_pairs(args.dataset_root)
    if not pairs:
        print('未找到配对数据：', args.dataset_root)
        return

    # 运行日志
    logger = RunLogger('run_data_stats', name, results_root=args.output_dir)
    logger.log_params(vars(args))

    sizes, brights, sats, sky_ratios = [], [], [], []
    for hazy_path, _ in pairs:
        img = imread_safe(hazy_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        sizes.append((w, h))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        brights.append(float(hsv[..., 2].mean()) / 255.0)
        sats.append(float(hsv[..., 1].mean()) / 255.0)
        mask = multifeature_sky_mask(img)
        sky_ratios.append(float(mask.mean()))

    widths = [s[0] for s in sizes]
    heights = [s[1] for s in sizes]

    def stats(v):
        a = np.array(v, dtype=np.float64)
        return float(a.mean()), float(a.std()), float(a.min()), float(a.max())

    b_mean, b_std, b_min, b_max = stats(brights)
    s_mean, s_std, s_min, s_max = stats(sats)
    k_mean, k_std, k_min, k_max = stats(sky_ratios)

    summary = {
        'dataset': name,
        'num_pairs': len(sizes),
        'width_range': f'{min(widths)}-{max(widths)}',
        'height_range': f'{min(heights)}-{max(heights)}',
        'brightness_mean': round(b_mean, 4),
        'brightness_std': round(b_std, 4),
        'brightness_range': f'{b_min:.3f}-{b_max:.3f}',
        'saturation_mean': round(s_mean, 4),
        'saturation_std': round(s_std, 4),
        'sky_ratio_mean': round(k_mean, 4),
        'sky_ratio_std': round(k_std, 4),
        'sky_ratio_range': f'{k_min:.3f}-{k_max:.3f}',
    }

    csv_path = os.path.join(logger.run_dir, f'{name}_data_stats.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)
    logger.save_artifact(csv_path, top_level_name=f'{name}_data_stats.csv')
    logger.log_result(summary)

    print(f'===== {name} 数据统计 =====')
    for k, v in summary.items():
        print(f'{k:<18}{v}')
    print('saved', csv_path)
    print(f'本次运行归档目录：{logger.run_dir}')


if __name__ == '__main__':
    main()