# -*- coding: utf-8 -*-
"""
改进暗通道先验去雾算法（本专利技术方案实现）。

与原始DCP（最接近现有技术）的区别特征：
    特征一：多特征融合的天空区域自适应识别
        - 亮度特征  V（天空区域通常亮度高）
        - 饱和度特征 S（天空区域饱和度低）
        - 梯度特征  G（天空区域纹理平坦、梯度幅值低）
        三特征归一化加权融合得分，Otsu自适应阈值分割，
        形态学开闭 + 连通域面积过滤，得到二值天空掩码；
        当融合得分整体低于下限时判定图像不含天空，自动退化为常规处理。
    特征二：天空/非天空分区差异化透射率补偿
        - 对天空区域抬升透射率下限 t0_sky（抑制过增强与色彩失真）
        - 对非天空区域保持常规下限 t0_ground
        - 经掩码软融合（高斯平滑）实现边界平滑过渡
        随后统一执行导向滤波精修。

注：大气光估计沿用常规暗通道最亮像素集平均方案（与基线一致，
   不属于本方案区别特征）。
"""

import cv2
import numpy as np

from .dcp import (
    dark_channel,
    estimate_atmospheric_light,
    estimate_transmission,
    guided_filter,
    recover_image,
)


def multifeature_sky_mask(img_bgr, w_bright=0.4, w_lowsat=0.35, w_flat=0.25,
                          score_thresh=None, abs_score_min=0.45,
                          morph_k=5, min_area_ratio=0.01, use_position_prior=False,
                          v_region_min=0.35, return_score=False):
    """多特征融合的天空区域自适应识别。

    Args:
        img_bgr: 雾天图像，BGR，uint8，[0, 255]。
        w_bright: 亮度特征权重。
        w_lowsat: 低饱和度特征权重。
        w_flat: 低梯度（平坦）特征权重。
        score_thresh: 融合得分分割阈值；None 时使用 Otsu 自适应阈值。
        abs_score_min: 融合得分均值低于该值时判定无天空区域。
        morph_k: 形态学开闭运算核尺寸。
        min_area_ratio: 最小连通域面积（相对图像总面积）。
        use_position_prior: 是否叠加"天空位于图像上部"的位置先验。
        v_region_min: 连通域平均亮度下限（剔除暗色平坦误判区域）。
        return_score: 是否额外返回融合得分图。

    Returns:
        二值天空掩码 uint8（1=天空，0=非天空）；
        若 return_score=True，则返回 (mask, score)。
    """
    h, w = img_bgr.shape[:2]

    # ---------- 特征提取 ----------
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2].astype(np.float64) / 255.0     # 亮度特征
    S = hsv[..., 1].astype(np.float64) / 255.0     # 饱和度特征
    low_sat = 1.0 - S                               # 低饱和度得分（越接近1越像天空）

    # 梯度特征：Sobel 梯度幅值，归一化后取反（越平坦得分越高）
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad_norm = grad / (np.percentile(grad, 99) + 1e-6)   # 99分位归一化，抗离群
    grad_norm = np.clip(grad_norm, 0.0, 1.0)
    flat = 1.0 - grad_norm                          # 平坦度得分

    # ---------- 加权融合 ----------
    score = w_bright * V + w_lowsat * low_sat + w_flat * flat
    score = np.clip(score, 0.0, 1.0)

    # ---------- 分割 ----------
    score_u8 = (score * 255).astype(np.uint8)

    # 全局得分过低：判定图像不含天空区域，返回全零掩码（触发常规处理）
    if score.mean() < abs_score_min:
        mask = np.zeros((h, w), dtype=np.uint8)
        if return_score:
            return mask, score
        return mask

    if score_thresh is None:
        # Otsu 自适应阈值（在融合得分图上）
        thr, mask = cv2.threshold(score_u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(score_u8, int(score_thresh * 255), 1, cv2.THRESH_BINARY)

    mask = mask.astype(np.uint8)

    # ---------- 形态学后处理 ----------
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # 去除零星噪点
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 填补小空洞

    # ---------- 连通域面积过滤 + 亮度一致性校验 ----------
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = int(min_area_ratio * h * w)
    filtered = np.zeros_like(mask)
    for i in range(1, num_labels):  # 跳过背景标签0
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        comp = (labels == i).astype(np.uint8)
        # 亮度一致性校验：剔除暗色但平坦的误判区域（如夜间阴影、暗色背景）
        mean_v = float(V[comp > 0].mean())
        if mean_v < v_region_min:
            continue
        if use_position_prior:
            # 位置先验：天空区域重心位于图像上半部分
            ys, xs = np.nonzero(comp)
            if len(ys) == 0 or ys.mean() > 0.55 * h:
                continue
        filtered |= comp
    mask = filtered

    if return_score:
        return mask, score
    return mask


def partition_transmission_compensation(t, sky_mask, t0_sky=0.5, t0_ground=0.1,
                                       blur_sigma=3.0, adaptive_gate=True, mu_ref=0.5):
    """天空/非天空分区差异化透射率补偿（含雾浓度自适应门控）。

    对天空区域采用较高的透射率下限 t0_sky（天空本身辐射接近大气光，
    不应被强去雾），对非天空区域采用常规下限 t0_ground；
    以高斯平滑后的软掩码加权融合，保证区域边界无突变。

    雾浓度自适应门控：稠密雾场景中天空区域被浓雾覆盖、全图透射率
    普遍偏低，固定下限反而保留雾、造成复原偏差。因此以全图初始
    透射率均值 mu 作为雾浓度指标，线性调节天空补偿下限：

        t0s_eff = t0_ground + (t0_sky - t0_ground) * min(1, mu / mu_ref)

    其中 mu_ref 为参考透射率均值。轻中度雾（mu >= mu_ref）时全额补偿，
    浓雾（mu -> 0）时天空下限自动收缩至 t0_ground。

    Args:
        t: 原始透射率图，float64，[0,1]。
        sky_mask: 二值天空掩码 uint8，1=天空。
        t0_sky: 天空区域透射率下限（轻中度雾全额补偿时的值）。
        t0_ground: 非天空区域透射率下限。
        blur_sigma: 掩码高斯平滑标准差。
        adaptive_gate: 是否启用雾浓度自适应门控。
        mu_ref: 参考全图透射率均值（全额补偿门限）。

    Returns:
        补偿后的透射率图，float64，[0,1]。
    """
    soft = sky_mask.astype(np.float64)
    if soft.max() < 0.5:
        # 无天空区域：仅施加常规下限
        return np.maximum(t, t0_ground)

    t0s_eff = t0_sky
    if adaptive_gate:
        mu = float(np.mean(t))
        ratio = min(1.0, max(0.0, mu / mu_ref))
        t0s_eff = t0_ground + (t0_sky - t0_ground) * ratio

    soft = cv2.GaussianBlur(soft, (0, 0), sigmaX=blur_sigma)
    soft = np.clip(soft, 0.0, 1.0)

    t_ground = np.maximum(t, t0_ground)
    t_sky = np.maximum(t, t0s_eff)

    # 软融合：天空区域趋近 t_sky，非天空区域趋近 t_ground
    t_comp = (1.0 - soft) * t_ground + soft * t_sky
    return np.clip(t_comp, 0.0, 1.0)


def dehaze_improved(img_bgr, patch_size=15, omega=0.95, t0_ground=0.1,
                    top_ratio=0.001, guided_radius=40, guided_eps=1e-3,
                    w_bright=0.4, w_lowsat=0.35, w_flat=0.25,
                    score_thresh=None, abs_score_min=0.45,
                    t0_sky=0.5, mask_blur_sigma=3.0, use_position_prior=False,
                    v_region_min=0.35, adaptive_gate=True, mu_ref=0.5):
    """改进DCP去雾完整流程。

    Args:
        img_bgr: 雾天图像，BGR，uint8，[0, 255]。
        patch_size: 暗通道窗口尺寸。
        omega: 去雾强度系数。
        t0_ground: 非天空区域透射率下限。
        top_ratio: 大气光候选像素比例。
        guided_radius: 导向滤波半径。
        guided_eps: 导向滤波正则项。
        w_bright/w_lowsat/w_flat: 天空识别三特征权重。
        score_thresh: 天空掩码分割阈值（None=Otsu）。
        abs_score_min: 无天空判定绝对下限。
        t0_sky: 天空区域透射率下限。
        mask_blur_sigma: 软掩码平滑参数。
        use_position_prior: 是否启用位置先验。
        v_region_min: 天空连通域平均亮度下限。

    Returns:
        (去雾图像 uint8 BGR, 精修后透射率图, 天空掩码, 大气光向量)
    """
    img = img_bgr.astype(np.float64)

    # 步骤1：暗通道与大气光估计（常规方案，与基线一致）
    dark = dark_channel(img, patch_size)
    A = estimate_atmospheric_light(img, dark, top_ratio)

    # 步骤2：原始透射率估计
    t = estimate_transmission(img, A, omega, patch_size)

    # 步骤3：多特征融合天空识别
    sky_mask = multifeature_sky_mask(
        img_bgr, w_bright=w_bright, w_lowsat=w_lowsat, w_flat=w_flat,
        score_thresh=score_thresh, abs_score_min=abs_score_min,
        use_position_prior=use_position_prior, v_region_min=v_region_min,
    )

    # 步骤4：分区差异化透射率补偿（雾浓度自适应门控）
    t_comp = partition_transmission_compensation(
        t, sky_mask, t0_sky=t0_sky, t0_ground=t0_ground,
        blur_sigma=mask_blur_sigma, adaptive_gate=adaptive_gate, mu_ref=mu_ref,
    )

    # 步骤5：导向滤波统一精修
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    t_refined = guided_filter(gray, t_comp, guided_radius, guided_eps)

    # 步骤6：大气散射模型反解
    J = recover_image(img, t_refined, A, t0_ground)
    return J.astype(np.uint8), t_refined, sky_mask, A