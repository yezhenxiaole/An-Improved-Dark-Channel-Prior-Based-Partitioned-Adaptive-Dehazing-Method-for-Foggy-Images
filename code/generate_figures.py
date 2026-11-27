# -*- coding: utf-8 -*-
"""
专利附图生成脚本：
    图1 总体流程图（步骤序号S1-S6 + 无天空判断分支）
    图5 定量指标对比柱状图（读取 *_methods_summary.csv）
    图6 t0s 敏感性曲线（读取 *_sensitivity.csv）
运行：
    python generate_figures.py --fig flowchart
    python generate_figures.py --fig all
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

# 中文字体设置（Windows 微软雅黑 / 黑体）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'patent', 'figures')


def _box(ax, x, y, w, h, text, fc='#EAF2FB', ec='#2B6CB0', fs=10.5, bold=False, rounded=0.015, lw=1.4):
    """绘制圆角矩形步骤框。"""
    patch = FancyBboxPatch(
        (x - w / 2, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rounded}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', zorder=4, linespacing=1.5)
    return patch


def _arrow(ax, x1, y1, x2, y2, style='-|>', ls='-', color='#1F4E79', text=None, text_offset=(0.05, 0)):
    """绘制箭头（y 轴向下，y1 < y2 表示向下）。"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, linewidth=1.4,
                                linestyle=ls, shrinkA=0, shrinkB=0), zorder=2)
    if text:
        ax.text((x1 + x2) / 2 + text_offset[0], (y1 + y2) / 2 + text_offset[1],
                text, fontsize=8.5, color='#8B0000', ha='left', va='center')


def draw_flowchart(path=None):
    fig, ax = plt.subplots(figsize=(8.6, 13.2))
    ax.set_xlim(0, 1.12)
    ax.set_ylim(1.02, -0.04)
    ax.axis('off')

    cx = 0.50
    w_main = 0.62

    # 输入（圆角，绿色系）
    _box(ax, cx, 0.020, 0.44, 0.045, '输入：雾天图像 I(x)', fc='#E8F5E9', ec='#2E7D32', bold=True, rounded=0.09)
    _arrow(ax, cx, 0.066, cx, 0.100)

    # S1
    _box(ax, cx, 0.100, w_main, 0.045,
         'S1　图像读取与预处理（归一化为浮点三通道）', fc='#EDF2FA')
    _arrow(ax, cx, 0.146, cx, 0.180)

    # S2
    _box(ax, cx, 0.180, w_main, 0.058,
         'S2　暗通道计算与大气光估计\n'
         'D(x) = min_{Ω} min_c I^c　；　A = mean(S), S 为 D 前0.1%像素集',
         fc='#EDF2FA', fs=9.5)
    _arrow(ax, cx, 0.239, cx, 0.273)

    # S3
    _box(ax, cx, 0.273, w_main, 0.045,
         'S3　初始透射率估计　t = 1 − ω·min_{Ω} min_c (I^c / A^c)', fc='#EDF2FA', fs=9.5)
    _arrow(ax, cx, 0.319, cx, 0.353)

    # S4 大框（含子步骤）
    s4_top, s4_h = 0.353, 0.148
    _box(ax, cx, s4_top, w_main + 0.06, s4_h, '', fc='#FDF6E3', ec='#B7791F', lw=1.8)
    ax.text(cx, s4_top + 0.016, 'S4　多特征融合天空区域识别', ha='center', va='top',
            fontsize=10.5, fontweight='bold', color='#7B341E', zorder=5)
    sub_lines = [
        'S4.1　HSV 变换，提取亮度 V、饱和度 S；Sobel 梯度经99%分位归一化取反得 G_n',
        'S4.2　加权融合得分　s(x) = w1·V + w2·(1 − S) + w3·(1 − G_n)',
        'S4.3　Otsu 最大类间方差自适应阈值分割',
        'S4.4　形态学开/闭运算 + 连通域面积与平均亮度双重筛选',
        'S4.5　输出天空区域掩码 M',
    ]
    for i, line in enumerate(sub_lines):
        ax.text(0.17, s4_top + 0.042 + i * 0.0195, line, fontsize=8.6, va='top', zorder=5)

    # 无天空判断（菱形）
    _arrow(ax, cx, s4_top + s4_h, cx, 0.520)
    diamond_cx, diamond_cy = 0.42, 0.560
    hw, hh = 0.155, 0.040
    ax.add_patch(Polygon(
        [(diamond_cx, diamond_cy - hh), (diamond_cx + hw, diamond_cy),
         (diamond_cx, diamond_cy + hh), (diamond_cx - hw, diamond_cy)],
        closed=True, facecolor='#FFF4E6', edgecolor='#C05621', linewidth=1.4, zorder=3))
    ax.text(diamond_cx, diamond_cy, '得分均值 ≥ 0.45？\n（含有效天空）', ha='center', va='center',
            fontsize=8.8, zorder=4)

    # 判断分支：是 → S5；否 → 退化路径汇入 S5
    _arrow(ax, diamond_cx, diamond_cy + hh, diamond_cx, 0.648, text='是', text_offset=(0.012, 0))
    # 否分支：右侧短路径汇入 S5 右边缘（箭头置于框上层，避免被遮挡）
    ax.plot([diamond_cx + hw, 0.885], [diamond_cy, diamond_cy], color='#1F4E79', lw=1.4, zorder=5)
    ax.plot([0.885, 0.885], [diamond_cy, 0.688], color='#1F4E79', lw=1.4, ls='--', zorder=5)
    ax.annotate('', xy=(0.845, 0.688), xytext=(0.885, 0.688),
                arrowprops=dict(arrowstyle='-|>', color='#1F4E79', linewidth=1.4, ls='--'), zorder=6)
    ax.text(0.575, 0.566, '否：M = 0（自动退化）', fontsize=8.0, color='#8B0000', va='bottom', ha='left')

    # S5
    _box(ax, cx, 0.650, w_main + 0.06, 0.080,
         'S5　分区差异化透射率补偿\n'
         't′(x) = [1 − β(x)]·max(t, t0g) + β(x)·max(t, t0s)，　t0s > t0g\n'
         '（β 为高斯平滑软掩码，保证边界平滑过渡）',
         fc='#FDF6E3', ec='#B7791F', lw=1.6, fs=9.0)

    # S5 → S6
    _arrow(ax, 0.42, 0.731, 0.42, 0.765)

    # S6
    _box(ax, cx, 0.765, w_main + 0.06, 0.075,
         'S6　导向滤波精修与模型反解\n'
         't″ = GuidedFilter(t′)；　J = (I − A) / max(t″, t0) + A',
         fc='#EDF2FA', ec='#2B6CB0', fs=9.2)

    # 输出
    _arrow(ax, 0.42, 0.841, 0.42, 0.878)
    _box(ax, cx, 0.878, 0.44, 0.045, '输出：去雾图像 J(x)', fc='#E8F5E9', ec='#2E7D32', bold=True, rounded=0.09)

    # 右侧图例说明
    ax.text(0.985, 0.10, '注：\n本流程全部由\n确定性传统算子\n构成，不含训练\n参数，计算复杂\n度可控、可复现。',
            fontsize=8.2, va='top', ha='left', color='#444444',
            bbox=dict(boxstyle='round,pad=0.5', fc='#F7FAFC', ec='#A0AEC0', lw=0.8))

    # 图题统一置于文档下方图注，图内不再重复标题

    path = path or os.path.join(FIG_DIR, 'fig1_flowchart.png')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', path)


def draw_methods_bar(csv_path, dataset_name, path=None):
    """图5：方法对照柱状图（PSNR/SSIM 双轴）。"""
    methods, psnrs, ssims = [], [], []
    with open(csv_path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            methods.append(row['method'])
            psnrs.append(float(row['psnr']))
            ssims.append(float(row['ssim']))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = ['#A0AEC0', '#E53E3E', '#ECC94B', '#2B6CB0']
    for ax, vals, title in [(axes[0], psnrs, 'PSNR (dB)'), (axes[1], ssims, 'SSIM')]:
        bars = ax.bar(range(len(methods)), vals, color=colors[:len(methods)], width=0.62)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=18, ha='right', fontsize=9)
        ax.set_title(title, fontsize=11)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.3f}', ha='center', va='bottom', fontsize=8.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle(f'{dataset_name} 数据集', fontsize=12, fontweight='bold')
    path = path or os.path.join(FIG_DIR, f'fig5_methods_bar_{dataset_name}.png')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', path)


def draw_combined_bar(results_dir, datasets, path=None):
    """图5：多数据集主实验对比柱状图（DCP vs 本发明，读取 *_per_image.csv）。"""
    available = []
    for ds in datasets:
        p = os.path.join(results_dir, f'{ds}_per_image.csv')
        if os.path.exists(p):
            available.append((ds, p))
    if not available:
        print('no per_image csv found, skip combined bar')
        return

    fig, axes = plt.subplots(1, len(available), figsize=(4.8 * len(available), 4.8), squeeze=False)
    axes = axes[0]

    method_names = ['原始DCP', '本发明']
    for ax, (ds, csv_path) in zip(axes, available):
        import csv as _csv
        psnr_dcp, psnr_imp, ssim_dcp, ssim_imp = [], [], [], []
        with open(csv_path, encoding='utf-8-sig') as f:
            for row in _csv.DictReader(f):
                psnr_dcp.append(float(row['psnr_dcp']))
                psnr_imp.append(float(row['psnr_improved']))
                ssim_dcp.append(float(row['ssim_dcp']))
                ssim_imp.append(float(row['ssim_improved']))
        import numpy as _np
        means = [_np.mean(psnr_dcp), _np.mean(psnr_imp)]
        errs = [_np.std(psnr_dcp) / _np.sqrt(len(psnr_dcp)),
                _np.std(psnr_imp) / _np.sqrt(len(psnr_imp))]

        bars = ax.bar(range(2), means, yerr=errs, capsize=4,
                      color=['#A0AEC0', '#2B6CB0'], width=0.5)
        ax.set_xticks(range(2))
        ax.set_xticklabels(method_names, fontsize=10)
        ax.set_ylabel('PSNR (dB)', fontsize=10.5)
        ax.set_title(f'{ds}（{len(psnr_dcp)}对）', fontsize=11.5)
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f'{v:.2f}',
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold')
        # 底部标注差值
        ax.text(0.5, 0.02, f'ΔPSNR = {means[1] - means[0]:+.2f} dB', transform=ax.transAxes,
                ha='center', fontsize=9.5, color='#C05621')
        ymax = max(max(means) + max(errs) + 1.4, 1.0)
        ax.set_ylim(0, ymax)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # 图题统一置于文档下方图注
    path = path or os.path.join(FIG_DIR, 'fig5_methods_bar_combined.png')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('saved', path)


def draw_sensitivity(csv_path, dataset_name, path=None):
    """图6：t0s 敏感性曲线。"""
    xs, psnrs, ssims = [], [], []
    with open(csv_path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            xs.append(float(row['t0_sky']))
            psnrs.append(float(row['psnr']))
            ssims.append(float(row['ssim']))

    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs = [xs[i] for i in order]
    psnrs = [psnrs[i] for i in order]
    ssims = [ssims[i] for i in order]

    fig, ax1 = plt.subplots(figsize=(7.4, 4.4))
    ax1.plot(xs, psnrs, 'o-', color='#2B6CB0', label='PSNR', linewidth=1.8)
    ax1.set_xlabel('天空区域透射率下限 t0s', fontsize=10.5)
    ax1.set_ylabel('PSNR (dB)', color='#2B6CB0', fontsize=10.5)
    ax1.tick_params(axis='y', labelcolor='#2B6CB0')

    ax2 = ax1.twinx()
    ax2.plot(xs, ssims, 's--', color='#C05621', label='SSIM', linewidth=1.8)
    ax2.set_ylabel('SSIM', color='#C05621', fontsize=10.5)
    ax2.tick_params(axis='y', labelcolor='#C05621')

    ax1.grid(alpha=0.25)
    path = path or os.path.join(FIG_DIR, f'fig6_sensitivity_{dataset_name}.png')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fig', default='flowchart', choices=['flowchart', 'all'])
    parser.add_argument('--results_dir',
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
    parser.add_argument('--datasets', default='O-HAZE,I-HAZE,Dense-Haze')
    args = parser.parse_args()

    if args.fig in ('flowchart', 'all'):
        draw_flowchart()

    if args.fig == 'all':
        for ds in args.datasets.split(','):
            m_csv = os.path.join(args.results_dir, f'{ds}_methods_summary.csv')
            s_csv = os.path.join(args.results_dir, f'{ds}_sensitivity.csv')
            if os.path.exists(m_csv):
                draw_methods_bar(m_csv, ds)
            if os.path.exists(s_csv):
                draw_sensitivity(s_csv, ds)
        # 合并柱状图（图5）
        draw_combined_bar(args.results_dir, args.datasets.split(','))