# -*- coding: utf-8 -*-
"""
消融与对照实验脚本：
    (1) 方法对照：原始DCP、事后亮度调整版（现有技术思路）、本发明完整方案；
    (2) 消融实验：天空识别但取消分区补偿（t0_sky = t0_ground）；
    (3) 敏感性实验：扫描天空区域透射率下限 t0_sky。

用法：
    python run_ablation.py --dataset_root ../data/O-HAZE --dataset_name O-HAZE --mode methods
    python run_ablation.py --dataset_root ../data/O-HAZE --dataset_name O-HAZE --mode sensitivity
"""

import argparse
import csv
import functools
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from explog import RunLogger
from dehaze import dehaze_dcp, dehaze_improved
from dehaze.postadjust import dehaze_postadjust
from dehaze.utils import imread_safe, compute_metrics, find_dataset_pairs


def _m_dcp(img_bgr):
    """原始DCP：仅取去雾结果。"""
    return dehaze_dcp(img_bgr)[0]


def _m_improved_t0s(img_bgr, t0_sky):
    """改进算法（指定 t0_sky）：仅取去雾结果。供 partial 构造。"""
    return dehaze_improved(img_bgr, t0_sky=t0_sky)[0]


def _eval_one_pair(job):
    """单个（雾图，GT）对：读图并对全部方法计算指标。供多进程调用。"""
    hazy_path, gt_path, methods_spec, max_side = job
    hazy = imread_safe(hazy_path)
    gt = imread_safe(gt_path)
    if hazy is None or gt is None:
        return None

    # 数据整理规范：hazy/GT 同步双三次重采样至统一最长边
    if max_side and max(hazy.shape[:2]) > max_side:
        scale = max_side / max(hazy.shape[:2])
        hazy = cv2.resize(hazy, (int(round(hazy.shape[1] * scale)), int(round(hazy.shape[0] * scale))),
                          interpolation=cv2.INTER_CUBIC)
        gt = cv2.resize(gt, (hazy.shape[1], hazy.shape[0]), interpolation=cv2.INTER_CUBIC)
    elif gt.shape[:2] != hazy.shape[:2]:
        gt = cv2.resize(gt, (hazy.shape[1], hazy.shape[0]))

    stem = os.path.splitext(os.path.basename(hazy_path))[0]
    per_method = {}
    for name, fn in methods_spec:
        out = fn(hazy)
        p, s = compute_metrics(out, [gt])
        per_method[name] = (round(p, 4), round(s, 4))
    return stem, per_method


def evaluate_dataset(pairs, methods, max_images=None, workers=1, max_side=1600):
    """对多个方法在同一数据集上批量评估（支持多进程并行）。

    Args:
        pairs: [(hazy, gt), ...]。
        methods: {方法名: callable(hazy)->result}。
        max_images: 限制图像数量（调试）。
        workers: 并行进程数，>1 时启动多进程。

    Returns:
        {方法名: (avg_psnr, avg_ssim, 逐图记录)}
    """
    if max_images:
        pairs = pairs[:max_images]
    results = {name: {'psnr': [], 'ssim': [], 'per_image': []} for name in methods}

    if workers > 1:
        import multiprocessing as mp
        specs = list(methods.items())
        jobs = [(hp, gp, specs, max_side) for hp, gp in pairs]
        with mp.Pool(workers) as pool:
            for idx, item in enumerate(pool.imap_unordered(_eval_one_pair, jobs), 1):
                if item is not None:
                    stem, per_method = item
                    for name, (p, s) in per_method.items():
                        results[name]['psnr'].append(p)
                        results[name]['ssim'].append(s)
                        results[name]['per_image'].append({'image': stem, 'psnr': p, 'ssim': s})
                if idx % 5 == 0 or idx == len(jobs):
                    print(f'  评估进度 {idx}/{len(jobs)}', flush=True)
    else:
        for idx, (hazy_path, gt_path) in enumerate(pairs, 1):
            item = _eval_one_pair((hazy_path, gt_path, list(methods.items()), max_side))
            if item is not None:
                stem, per_method = item
                for name, (p, s) in per_method.items():
                    results[name]['psnr'].append(p)
                    results[name]['ssim'].append(s)
                    results[name]['per_image'].append({'image': stem, 'psnr': p, 'ssim': s})
            if idx % 5 == 0 or idx == len(pairs):
                print(f'  评估进度 {idx}/{len(pairs)}', flush=True)

    summary = {}
    for name in methods:
        d = results[name]
        if d['psnr']:
            summary[name] = (float(np.mean(d['psnr'])), float(np.mean(d['ssim'])), d['per_image'])
    return summary


def main():
    parser = argparse.ArgumentParser(description='消融 / 敏感性实验')
    parser.add_argument('--dataset_root', required=True)
    parser.add_argument('--dataset_name', default=None)
    parser.add_argument('--output_dir', default='results')
    parser.add_argument('--max_images', type=int, default=None)
    parser.add_argument('--mode', choices=['methods', 'sensitivity'], default='methods')
    parser.add_argument('--t0_list', default='0.1,0.2,0.3,0.4,0.5,0.6,0.7',
                        help='敏感性实验的t0_sky取值列表（逗号分隔）')
    parser.add_argument('--workers', type=int, default=1, help='并行进程数（默认1，建议CPU线程数）')
    parser.add_argument('--max_side', type=int, default=1600,
                        help='评测分辨率统一最长边（0=原始分辨率）')
    args = parser.parse_args()

    name = args.dataset_name or os.path.basename(os.path.normpath(args.dataset_root))
    os.makedirs(args.output_dir, exist_ok=True)
    pairs = find_dataset_pairs(args.dataset_root)
    if not pairs:
        print('未找到配对数据：', args.dataset_root)
        return

    # 运行日志：参数配置写入 experiments.log（追加式，保留全部过往记录）
    logger = RunLogger('run_ablation', name, results_root=args.output_dir)
    logger.log_params(vars(args))

    if args.mode == 'methods':
        methods = {
            '原始DCP': _m_dcp,
            '事后亮度调整版': dehaze_postadjust,
            '消融-识别不补偿(t0s=t0g=0.1)': functools.partial(_m_improved_t0s, t0_sky=0.1),
            '本发明-完整(t0s=0.5)': functools.partial(_m_improved_t0s, t0_sky=0.5),
        }
        summary = evaluate_dataset(pairs, methods, args.max_images, workers=args.workers, max_side=args.max_side)

        print(f'\n===== {name} 方法对照（平均） =====')
        print(f'{"方法":<32}{"PSNR(dB)":>10}{"SSIM":>10}')
        rows = []
        for mname, (p, s, per) in summary.items():
            print(f'{mname:<30}{p:>12.4f}{s:>10.4f}')
            rows.append({'method': mname, 'psnr': round(p, 4), 'ssim': round(s, 4)})
        with open(os.path.join(logger.run_dir, f'{name}_methods_summary.csv'), 'w',
                  newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=['method', 'psnr', 'ssim'])
            w.writeheader()
            w.writerows(rows)
        logger.save_artifact(os.path.join(logger.run_dir, f'{name}_methods_summary.csv'),
                             top_level_name=f'{name}_methods_summary.csv')
        logger.log_result({r['method']: f"{r['psnr']}/{r['ssim']}" for r in rows})

    else:  # sensitivity
        t0_values = [float(v) for v in args.t0_list.split(',')]
        methods = {}
        for t0 in t0_values:
            methods[f't0s={t0:.1f}'] = functools.partial(_m_improved_t0s, t0_sky=t0)
        summary = evaluate_dataset(pairs, methods, args.max_images, workers=args.workers, max_side=args.max_side)

        print(f'\n===== {name} t0s 敏感性 =====')
        print(f'{"t0_sky":<10}{"PSNR(dB)":>10}{"SSIM":>10}')
        rows = []
        for mname, (p, s, per) in summary.items():
            print(f'{mname:<10}{p:>12.4f}{s:>10.4f}')
            rows.append({'t0_sky': mname.split('=')[1], 'psnr': round(p, 4), 'ssim': round(s, 4)})
        with open(os.path.join(logger.run_dir, f'{name}_sensitivity.csv'), 'w',
                  newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=['t0_sky', 'psnr', 'ssim'])
            w.writeheader()
            w.writerows(rows)
        logger.save_artifact(os.path.join(logger.run_dir, f'{name}_sensitivity.csv'),
                             top_level_name=f'{name}_sensitivity.csv')
        logger.log_result({f"t0s={r['t0_sky']}": f"{r['psnr']}/{r['ssim']}" for r in rows})
    print(f'本次运行归档目录：{logger.run_dir}')


if __name__ == '__main__':
    main()