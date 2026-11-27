# -*- coding: utf-8 -*-
"""
生成专利附图所需的具体示例图：
    图2　天空识别中间结果（原图 / 融合得分图 / 天空掩码叠加）
    图3　分区透射率补偿对比（原始透射率图 / 补偿后透射率图）
    图4　去雾效果四联对比（雾图 / DCP / 本发明 / 参考图）
用法：
    python make_examples.py --dataset_root ../data/O-HAZE --out_dir ../patent/figures --num 3
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dehaze import dehaze_dcp, dehaze_improved, multifeature_sky_mask
from dehaze.utils import imread_safe, find_dataset_pairs

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def save_fig2(hazy, out_path, tag=''):
    """图2：原图 / 三特征融合得分图 / 天空掩码叠加。

    同时按数据存储规范输出两个中间数据文件：
        - 掩码单通道PNG（0/255二值，存储占用为三通道图的约1/3）；
        - 得分图uint8量化PNG（[0,1]映射到[0,255]，供快速复核）。
    """
    mask, score = multifeature_sky_mask(hazy, return_score=True)

    # --- 中间数据存储（单通道 + uint8 量化）---
    base, _ = os.path.splitext(out_path)
    mask_u8 = (mask * 255).astype(np.uint8)              # 掩码单通道二值
    cv2.imwrite(base + '_mask_1ch.png', mask_u8)
    score_u8 = (np.clip(score, 0, 1) * 255).astype(np.uint8)  # 得分图量化
    cv2.imwrite(base + '_score_u8.png', score_u8)

    vis = hazy.copy()
    overlay = vis.copy()
    overlay[mask > 0] = (0, 0, 255)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    titles = ['(a) 输入雾天图像', '(b) 三特征加权融合得分图', '(c) 天空区域掩码（红色叠加）']
    for ax, img, t in zip(axes, [cv2.cvtColor(hazy, cv2.COLOR_BGR2RGB), score, cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)], titles):
        if img is score:
            ax.imshow(img, cmap='jet', vmin=0, vmax=1)
        else:
            ax.imshow(img)
        ax.set_title(t, fontsize=10.5)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('saved', out_path)
    print('saved', base + '_mask_1ch.png')
    print('saved', base + '_score_u8.png')


def save_fig3(hazy, out_path):
    """图3：原始透射率图 / 补偿后透射率图。"""
    # 复算中间量
    from dehaze.dcp import dark_channel, estimate_atmospheric_light, estimate_transmission, guided_filter
    from dehaze.improved import partition_transmission_compensation

    img = hazy.astype(np.float64)
    dark = dark_channel(img, 15)
    A = estimate_atmospheric_light(img, dark, 0.001)
    t = estimate_transmission(img, A, 0.95, 15)
    mask = multifeature_sky_mask(hazy)
    t_comp = partition_transmission_compensation(t, mask, t0_sky=0.5, t0_ground=0.1, blur_sigma=3.0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, tt, name in [(axes[0], t, '(a) 补偿前初始透射率图 t(x)'), (axes[1], t_comp, '(b) 分区补偿后透射率图 t′(x)')]:
        im = ax.imshow(tt, cmap='gray', vmin=0, vmax=1)
        ax.set_title(name, fontsize=10.5)
        ax.axis('off')
    plt.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('saved', out_path)


def save_fig4(hazy, dcp_img, imp_img, gt, out_path):
    """图4：雾图 / DCP / 本发明 / 参考图 四联。"""
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6))
    titles = ['(a) 雾图', '(b) 原始DCP', '(c) 本发明', '(d) 真实参考']
    for ax, img, t in zip(axes, [hazy, dcp_img, imp_img, gt], titles):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=10.5)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('saved', out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', required=True)
    parser.add_argument('--out_dir', default='../patent/figures')
    parser.add_argument('--num', type=int, default=3, help='图4选取的示例数量')
    parser.add_argument('--example_idx', type=int, default=0, help='图2/图3示例图索引（默认0，可用scan_best_example.py选择）')
    parser.add_argument('--example_num', default=None, help='图2/图3示例图文件名（优先于索引，如02_outdoor_hazy）')
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out_dir))
    os.makedirs(out_dir, exist_ok=True)

    pairs = find_dataset_pairs(args.dataset_root)
    if not pairs:
        print('未找到配对数据')
        return

    # 图2/图3：选取指定示例图（scan_best_example.py 已按掩码质量优选）
    if args.example_num:
        idx = next((i for i, (h, _) in enumerate(pairs)
                    if os.path.splitext(os.path.basename(h))[0].lower() == args.example_num.lower()), 0)
    else:
        idx = args.example_idx
    hazy0 = imread_safe(pairs[idx][0])
    max_side = 1600
    if max(hazy0.shape[:2]) > max_side:  # 与实验口径一致的重采样
        s = max_side / max(hazy0.shape[:2])
        hazy0 = cv2.resize(hazy0, (int(round(hazy0.shape[1] * s)), int(round(hazy0.shape[0] * s))),
                           interpolation=cv2.INTER_CUBIC)
    save_fig2(hazy0, os.path.join(out_dir, 'fig2_sky_identification.png'))
    save_fig3(hazy0, os.path.join(out_dir, 'fig3_transmission_compensation.png'))

    # 图4：选前num张示例
    for i, (hazy_path, gt_path) in enumerate(pairs[:args.num], 1):
        hazy = imread_safe(hazy_path)
        gt = imread_safe(gt_path)
        if gt.shape[:2] != hazy.shape[:2]:
            gt = cv2.resize(gt, (hazy.shape[1], hazy.shape[0]))
        dcp_img, _, _, _ = dehaze_dcp(hazy)
        imp_img, _, _, _ = dehaze_improved(hazy, t0_sky=0.5)
        if max(hazy.shape[:2]) > max_side:
            s2 = max_side / max(hazy.shape[:2])
            hazy_r = cv2.resize(hazy, (int(round(hazy.shape[1] * s2)), int(round(hazy.shape[0] * s2))),
                                interpolation=cv2.INTER_CUBIC)
            dcp_r = cv2.resize(dcp_img, (hazy_r.shape[1], hazy_r.shape[0]), interpolation=cv2.INTER_CUBIC)
            imp_r = cv2.resize(imp_img, (hazy_r.shape[1], hazy_r.shape[0]), interpolation=cv2.INTER_CUBIC)
            gt_r = cv2.resize(gt, (hazy_r.shape[1], hazy_r.shape[0]), interpolation=cv2.INTER_CUBIC)
            save_fig4(hazy_r, dcp_r, imp_r, gt_r, os.path.join(out_dir, f'fig4_compare_{i}.png'))
        else:
            save_fig4(hazy, dcp_img, imp_img, gt, os.path.join(out_dir, f'fig4_compare_{i}.png'))


if __name__ == '__main__':
    main()