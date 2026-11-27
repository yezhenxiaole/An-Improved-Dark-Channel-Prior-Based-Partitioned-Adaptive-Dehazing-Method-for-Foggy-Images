# -*- coding: utf-8 -*-
"""扫描O-HAZE选出天空识别质量最好的示例图（掩码在上部、连通、占比合理）。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from dehaze.improved import multifeature_sky_mask
from dehaze.utils import imread_safe, find_dataset_pairs


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.join(base, 'data', 'O-HAZE', '# O-HAZY NTIRE 2018')
    pairs = find_dataset_pairs(root)

    best, best_score = None, -1
    for i, (hazy_path, _) in enumerate(pairs):
        img = imread_safe(hazy_path)
        if img is None:
            continue
        # 与实验一致的重采样
        scale = 1600 / max(img.shape[:2])
        if scale < 1.0:
            img = cv2.resize(img, (int(round(img.shape[1] * scale)),
                                   int(round(img.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)

        mask = multifeature_sky_mask(img)
        ratio = float(mask.mean())
        if not (0.18 <= ratio <= 0.55):
            continue  # 天空占比过小或过大都不理想

        # 评分：掩码位于图像上部（行权重）+ 掩码连通性（最大连通域占掩码比）+ 天空区亮度高
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num <= 1:
            continue
        largest = max(stats[1:, cv2.CC_STAT_AREA])
        compact = largest / max(mask.sum(), 1)

        ys, xs = np.nonzero(mask)
        upper = float((ys < img.shape[0] * 0.55).mean())  # 掩码在上部的比例

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        V = hsv[..., 2].astype(np.float64) / 255.0
        sky_bright = float(V[mask > 0].mean())

        score = 0.4 * upper + 0.35 * compact + 0.25 * sky_bright
        print(f'{i:2d} {os.path.basename(hazy_path):24s} ratio={ratio:.3f} upper={upper:.2f} compact={compact:.2f} bright={sky_bright:.2f} score={score:.3f}')
        if score > best_score:
            best, best_score = (i, hazy_path, ratio, upper, compact), score

    print()
    if best:
        print('BEST:', best)


if __name__ == '__main__':
    main()