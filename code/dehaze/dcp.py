# -*- coding: utf-8 -*-
"""
原始暗通道先验（Dark Channel Prior, DCP）去雾算法实现。

复现依据：
    He K, Sun J, Tang X. Single image haze removal using dark channel prior.
    IEEE CVPR 2009 / TPAMI 2011.

本模块实现作为对比基线（最接近现有技术）的原始DCP：
    1) 暗通道计算（跨通道最小 + 局部窗口最小值）
    2) 大气光A估计（暗通道最亮像素集平均）
    3) 透射率t估计（1 - omega * 暗通道归一化图）
    4) 导向滤波精修透射率
    5) 大气散射模型反解去雾图像
"""

import cv2
import numpy as np


def dark_channel(img, patch_size=15):
    """计算暗通道图。

    Args:
        img: 雾天图像，BGR 顺序，float64 类型，取值范围 [0, 255]。
        patch_size: 局部窗口尺寸，取奇数，默认 15。

    Returns:
        暗通道图，float64，形状与 img 前两维一致。

    Note:
        暗通道定义为：
            D(x) = min_{y in Omega(x)} ( min_{c in {B,G,R}} I^c(y) )
        其中 Omega(x) 为以 x 为中心的局部窗口。
    """
    if img.dtype != np.float64:
        img = img.astype(np.float64)

    # 步骤1：逐像素跨 B/G/R 通道取最小值
    min_channel = np.min(img, axis=2)

    # 步骤2：在局部窗口内取最小值（腐蚀操作等价于矩形核最小值滤波）
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_channel, kernel)
    return dark


def estimate_atmospheric_light(img, dark, top_ratio=0.001):
    """估计大气光值 A。

    策略：在暗通道图中选取亮度最高的 top_ratio 比例像素，
    以其在原图中的平均颜色作为大气光。

    Args:
        img: 雾天图像，BGR，float64，[0, 255]。
        dark: 暗通道图。
        top_ratio: 最亮像素集占比，默认 0.1%。

    Returns:
        大气光向量，形状 (3,)，BGR 顺序，float64。
    """
    h, w = dark.shape
    num = max(int(h * w * top_ratio), 1)

    # 暗通道值降序排列，取前 num 个像素索引
    flat_dark = dark.ravel()
    idx = np.argsort(flat_dark)[-num:]

    pixels = img.reshape(-1, 3)[idx]
    # 为避免个别纯白噪声点主导，取候选像素的平均颜色
    A = np.mean(pixels, axis=0)
    return A


def estimate_transmission(img, A, omega=0.95, patch_size=15):
    """估计透射率图 t。

    依据大气散射模型与暗通道先验推导：
        t(x) = 1 - omega * min_{y in Omega(x)} ( min_c ( I^c(y) / A^c ) )
    其中 omega 为去雾强度系数（保留少量雾感，使图像更自然）。

    Args:
        img: 雾天图像，BGR，float64，[0, 255]。
        A: 大气光向量，形状 (3,)。
        omega: 去雾强度系数，默认 0.95。
        patch_size: 局部窗口尺寸。

    Returns:
        透射率图，float64，[0, 1]。
    """
    A_safe = np.maximum(A, 1e-6)
    norm_img = img / A_safe                       # 逐通道归一化
    dark_norm = dark_channel(norm_img, patch_size)  # 归一化图的暗通道
    t = 1.0 - omega * dark_norm
    return np.clip(t, 0.0, 1.0)


def guided_filter(guide, src, radius=40, eps=1e-3):
    """导向滤波（Guided Filter），用于透射率图边缘保持精修。

    复现依据：
        He K, Sun J, Tang X. Guided image filtering. ECCV 2010 / TPAMI 2013.

    Args:
        guide: 引导图，单通道 float64，[0, 255]（内部归一化）。
        src: 待滤波图（透射率），单通道 float64。
        radius: 滤波窗口半径。
        eps: 正则化参数，控制边缘保持强度。

    Returns:
        精修后的单通道图像，float64，尺度与输入一致。
    """
    if guide.dtype != np.float64:
        guide = guide.astype(np.float64)

    # 归一化到 [0,1] 以提高数值稳定性
    scale = 255.0 if guide.max() > 2.0 else 1.0
    I = guide / scale
    p = src.astype(np.float64)

    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I = cv2.boxFilter(I, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    mean_Ip = cv2.boxFilter(I * p, -1, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, -1, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)

    q = mean_a * I + mean_b
    return q


def recover_image(img, t, A, t0=0.1):
    """依据大气散射模型反解无雾图像。

        J(x) = ( I(x) - A ) / max( t(x), t0 ) + A

    Args:
        img: 雾天图像，BGR，float64，[0, 255]。
        t: 透射率图，float64。
        A: 大气光向量，形状 (3,)。
        t0: 透射率下限，防止除零与过度放大噪声。

    Returns:
        去雾图像，float64，[0, 255]。
    """
    t_safe = np.maximum(t, t0)[..., np.newaxis]
    J = (img - A) / t_safe + A
    return np.clip(J, 0.0, 255.0)


def dehaze_dcp(img_bgr, patch_size=15, omega=0.95, t0=0.1,
               top_ratio=0.001, guided_radius=40, guided_eps=1e-3):
    """原始DCP去雾完整流程（基线方法）。

    Args:
        img_bgr: 雾天图像，BGR，uint8 或 float，[0, 255]。
        patch_size: 暗通道窗口尺寸。
        omega: 去雾强度系数。
        t0: 透射率下限。
        top_ratio: 大气光候选像素比例。
        guided_radius: 导向滤波半径。
        guided_eps: 导向滤波正则项。

    Returns:
        (去雾图像 uint8 BGR, 透射率图 float64, 大气光向量, 暗通道图)
    """
    img = img_bgr.astype(np.float64)

    dark = dark_channel(img, patch_size)
    A = estimate_atmospheric_light(img, dark, top_ratio)
    t = estimate_transmission(img, A, omega, patch_size)

    # 导向滤波精修：以灰度图为引导
    gray = cv2.cvtColor(img_bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)
    t_refined = guided_filter(gray, t, guided_radius, guided_eps)

    J = recover_image(img, t_refined, A, t0)
    return J.astype(np.uint8), t_refined, A, dark