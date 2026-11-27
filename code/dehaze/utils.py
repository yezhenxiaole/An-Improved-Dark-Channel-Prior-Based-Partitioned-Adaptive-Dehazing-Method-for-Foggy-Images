# -*- coding: utf-8 -*-
"""工具函数：数据集扫描配对、评估指标、可视化对比。"""

import os
import glob

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def imread_safe(path, flags=cv2.IMREAD_COLOR):
    """可靠的图像读取：np.fromfile + cv2.imdecode，兼容中文与#路径。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None

# 去除文件名中的有雾/无雾标记后缀，得到可配对的主干
_STRIP_SUFFIXES = ('_gt', '-gt', '_hazy', '-hazy', '_haze', '-haze', '_clear', '-clear')


def norm_stem(filename):
    """归一化文件名主干（去除扩展名与有雾/无雾标记后缀）。"""
    s = os.path.splitext(os.path.basename(filename))[0].lower()
    changed = True
    while changed:
        changed = False
        for suf in _STRIP_SUFFIXES:
            if s.endswith(suf):
                s = s[:-len(suf)]
                changed = True
    return s


def find_dataset_pairs(root):
    """扫描数据集根目录，返回雾图与参考无雾图（GT）的配对列表。

    兼容常见公开数据集（O-HAZE / I-HAZE / Dense-Haze）的目录结构：
        root/hazy/*.jpg        root/GT/*.jpg
        root/hazy/*.png        root/GT/*.png
    匹配规则：去除扩展名及 "_GT/_hazy/_haze" 等标记后缀后同名配对。

    Args:
        root: 数据集根目录。

    Returns:
        [(hazy_path, gt_path), ...] 列表。
    """
    hazy_dirs, gt_dirs = [], []
    for d in os.listdir(root):
        full = os.path.join(root, d)
        if not os.path.isdir(full):
            continue
        low = d.lower()
        if 'haz' in low and 'gt' not in low and 'result' not in low:
            hazy_dirs.append(full)
        elif low in ('gt', 'clear', 'gt_small', 'gt-img', 'ground_truth') or low.endswith('gt'):
            gt_dirs.append(full)

    # 建立 GT 文件名索引（归一化主干）
    gt_index = {}
    for gd in gt_dirs:
        for f in glob.glob(os.path.join(gd, '*')):
            if not f.lower().endswith(IMG_EXTS):
                continue
            gt_index[norm_stem(f)] = f

    pairs = []
    for hd in hazy_dirs:
        for f in sorted(glob.glob(os.path.join(hd, '*'))):
            if not f.lower().endswith(IMG_EXTS):
                continue
            stem = norm_stem(f)
            if stem in gt_index:
                pairs.append((f, gt_index[stem]))
    return pairs


def compute_metrics(result_bgr, gt_bgr_list):
    """计算去雾结果相对参考图的 PSNR / SSIM。

    若存在多张参考图（个别数据集有左右视角参考），取指标最优者，
    与 NTIRE 官方评估口径一致。

    Args:
        result_bgr: 去雾结果，HxWx3 BGR uint8。
        gt_bgr_list: 参考无雾图列表（HxWx3 BGR uint8）。

    Returns:
        (psnr, ssim)
    """
    best_psnr, best_ssim = -1.0, -1.0
    for gt in gt_bgr_list:
        if gt.shape[:2] != result_bgr.shape[:2]:
            continue
        p = peak_signal_noise_ratio(gt, result_bgr, data_range=255)
        s = structural_similarity(gt, result_bgr, channel_axis=2, data_range=255)
        if p > best_psnr:
            best_psnr, best_ssim = p, s
    return best_psnr, best_ssim


def make_comparison_grid(hazy, dcp_img, improved_img, gt, path=None):
    """生成"雾图 / 原始DCP / 改进版 / 参考图"四联对比图，可选保存。"""
    tiles = []
    labels = ['HAZY', 'DCP', 'IMPROVED', 'GT']
    for img, lab in zip([hazy, dcp_img, improved_img, gt], labels):
        tile = img.copy()
        cv2.putText(tile, lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(tile, lab, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(tile)
    h = min(t.shape[0] for t in tiles)
    tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles]
    grid = np.concatenate(tiles, axis=1)
    if path:
        cv2.imwrite(path, grid)
    return grid


def save_mask_visualization(img, mask, path=None):
    """天空掩码叠加可视化（天空区域染红）。"""
    vis = img.copy()
    overlay = vis.copy()
    overlay[mask > 0] = (0, 0, 255)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    if path:
        cv2.imwrite(path, vis)
    return vis


def list_images(root):
    """列出目录下全部图像文件（递归）。"""
    out = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXTS):
                out.append(os.path.join(dirpath, f))
    return sorted(out)