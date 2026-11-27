# -*- coding: utf-8 -*-
"""
实验主脚本：在公开真实配对数据集（O-HAZE / I-HAZE / Dense-Haze）上
定量评估原始DCP（最接近现有技术）与本发明改进算法。

用法示例：
    python run_experiment.py --dataset_root ../data/O-HAZE --dataset_name O-HAZE
    python run_experiment.py --dataset_root ../data/O-HAZE --max_images 5 --save_visuals
"""

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

# 兼容从 code/ 目录直接运行
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from explog import RunLogger

from dehaze import dehaze_dcp, dehaze_improved
from dehaze.utils import (
    compute_metrics,
    find_dataset_pairs,
    make_comparison_grid,
    save_mask_visualization,
    imread_safe,
)


def _process_one(job):
    """单对图像的主实验处理（供多进程调用）：DCP、改进算法、指标、耗时。"""
    hazy_path, gt_path, improved_kwargs, max_side = job
    stem = os.path.splitext(os.path.basename(hazy_path))[0]
    hazy = imread_safe(hazy_path)
    gt = imread_safe(gt_path)
    if hazy is None or gt is None:
        return None

    # 数据整理规范：hazy/GT 同步双三次重采样至统一最长边（长边<=max_side才缩放）
    if max_side and max(hazy.shape[:2]) > max_side:
        scale = max_side / max(hazy.shape[:2])
        hazy = cv2.resize(hazy, (int(round(hazy.shape[1] * scale)), int(round(hazy.shape[0] * scale))),
                          interpolation=cv2.INTER_CUBIC)
        gt = cv2.resize(gt, (hazy.shape[1], hazy.shape[0]), interpolation=cv2.INTER_CUBIC)
    elif gt.shape[:2] != hazy.shape[:2]:
        gt = cv2.resize(gt, (hazy.shape[1], hazy.shape[0]))

    t_start = time.time()
    dcp_img, _, _, _ = dehaze_dcp(hazy)
    t_dcp = time.time() - t_start

    t_start = time.time()
    imp_img, imp_t, sky_mask, _ = dehaze_improved(hazy, **improved_kwargs)
    t_imp = time.time() - t_start

    psnr_dcp, ssim_dcp = compute_metrics(dcp_img, [gt])
    psnr_imp, ssim_imp = compute_metrics(imp_img, [gt])

    return stem, {
        'image': stem,
        'psnr_dcp': round(psnr_dcp, 4),
        'ssim_dcp': round(ssim_dcp, 4),
        'psnr_improved': round(psnr_imp, 4),
        'ssim_improved': round(ssim_imp, 4),
        'sky_ratio': round(float(sky_mask.mean()), 4),
        'time_dcp_s': round(t_dcp, 3),
        'time_improved_s': round(t_imp, 3),
    }


def run_on_dataset(dataset_root, dataset_name, output_dir, max_images=None,
                   save_visuals=False, improved_kwargs=None, workers=1, max_side=1600):
    """在单个数据集上批量评估。

    Returns:
        (逐图记录列表, 平均指标字典)
    """
    pairs = find_dataset_pairs(dataset_root)
    if max_images:
        pairs = pairs[:max_images]
    if not pairs:
        print(f'[WARN] {dataset_name}: 未找到雾图/GT配对，检查目录结构：{dataset_root}')
        return [], {}

    print(f'[{dataset_name}] 共 {len(pairs)} 对图像')

    vis_dir = os.path.join(output_dir, 'visuals', dataset_name)
    if save_visuals:
        os.makedirs(vis_dir, exist_ok=True)

    records = []
    improved_kwargs = improved_kwargs or {}

    if workers > 1:
        import multiprocessing as mp
        jobs = [(hp, gp, improved_kwargs, max_side) for hp, gp in pairs]
        with mp.Pool(workers) as pool:
            for i, item in enumerate(pool.imap_unordered(_process_one, jobs), 1):
                if item is not None:
                    stem, rec = item
                    records.append(rec)
                if i % 5 == 0 or i == len(jobs):
                    print(f'  {i}/{len(jobs)} 完成', flush=True)
        records.sort(key=lambda r: r['image'])
    else:
        for i, (hazy_path, gt_path) in enumerate(pairs, 1):
            item = _process_one((hazy_path, gt_path, improved_kwargs, max_side))
            if item is not None:
                stem, rec = item
                records.append(rec)
            if i % 5 == 0 or i == len(pairs):
                print(f'  {i}/{len(pairs)} 完成', flush=True)

    # 平均指标
    avg = {}
    if records:
        avg = {
            'psnr_dcp': float(np.mean([r['psnr_dcp'] for r in records])),
            'ssim_dcp': float(np.mean([r['ssim_dcp'] for r in records])),
            'psnr_improved': float(np.mean([r['psnr_improved'] for r in records])),
            'ssim_improved': float(np.mean([r['ssim_improved'] for r in records])),
            'sky_ratio': float(np.mean([r['sky_ratio'] for r in records])),
        }
    return records, avg


def main():
    parser = argparse.ArgumentParser(description='DCP vs 改进算法 定量对比实验')
    parser.add_argument('--dataset_root', required=True, help='数据集根目录')
    parser.add_argument('--dataset_name', default=None, help='数据集名称（默认取目录名）')
    parser.add_argument('--output_dir', default='results', help='结果输出目录')
    parser.add_argument('--max_images', type=int, default=None, help='最多处理图像数（调试用）')
    parser.add_argument('--save_visuals', action='store_true', help='保存对比图与天空掩码图')
    # 改进算法关键参数（便于敏感性实验扫描）
    parser.add_argument('--t0_sky', type=float, default=0.5, help='天空区透射率下限')
    parser.add_argument('--t0_ground', type=float, default=0.1, help='非天空区透射率下限')
    parser.add_argument('--workers', type=int, default=1, help='并行进程数（>1时自动跳过逐图可视化）')
    parser.add_argument('--max_side', type=int, default=1600,
                        help='评测分辨率统一最长边（0=原始分辨率）')
    args = parser.parse_args()

    dataset_name = args.dataset_name or os.path.basename(os.path.normpath(args.dataset_root))
    os.makedirs(args.output_dir, exist_ok=True)

    # 运行日志：参数配置写入 experiments.log（追加式，保留全部过往记录）
    logger = RunLogger('run_experiment', dataset_name, results_root=args.output_dir)
    logger.log_params(vars(args))

    save_visuals = args.save_visuals and args.workers == 1
    if args.save_visuals and args.workers > 1:
        print('[提示] 并行模式下不生成逐图可视化（附图由 make_examples.py 单独生成）')

    records, avg = run_on_dataset(
        args.dataset_root, dataset_name, args.output_dir,
        max_images=args.max_images, save_visuals=save_visuals,
        improved_kwargs={'t0_sky': args.t0_sky, 't0_ground': args.t0_ground},
        workers=args.workers, max_side=args.max_side,
    )

    if not records:
        print('无有效结果。')
        return

    # 逐图 CSV（先写入本次运行目录，再同步顶层固定名供汇总读取）
    csv_path = os.path.join(logger.run_dir, f'{dataset_name}_per_image.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    logger.save_artifact(csv_path, top_level_name=f'{dataset_name}_per_image.csv')

    # 平均指标归档（json）与运行日志
    summary = {
        'num_pairs': len(records),
        'psnr_dcp': round(avg['psnr_dcp'], 4),
        'ssim_dcp': round(avg['ssim_dcp'], 4),
        'psnr_improved': round(avg['psnr_improved'], 4),
        'ssim_improved': round(avg['ssim_improved'], 4),
        'sky_ratio': round(avg['sky_ratio'], 4),
    }
    logger.json_dump(summary, 'summary.json')
    logger.log_result(summary)

    print(f'\n===== {dataset_name} 平均结果 =====')
    print(f'{"指标":<20}{"原始DCP":>12}{"改进算法":>12}')
    print(f'{"PSNR(dB)":<20}{avg["psnr_dcp"]:>12.4f}{avg["psnr_improved"]:>12.4f}')
    print(f'{"SSIM":<20}{avg["ssim_dcp"]:>12.4f}{avg["ssim_improved"]:>12.4f}')
    print(f'{"平均天空占比":<18}{avg["sky_ratio"] * 100:>11.2f}%')
    print(f'\n逐图明细已保存：{csv_path}')
    print(f'本次运行归档目录：{logger.run_dir}')


if __name__ == '__main__':
    main()