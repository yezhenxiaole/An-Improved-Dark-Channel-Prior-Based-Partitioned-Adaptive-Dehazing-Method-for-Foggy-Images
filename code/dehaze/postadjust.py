# -*- coding: utf-8 -*-
"""
对照方法：事后亮度调整版去雾（模拟现有技术"先复原、后色调修正"思路）。

用于实验对照：先执行常规DCP复原，再对天空区域执行事后亮度/色调混合调整，
以验证"物理模型层面前置分区补偿"相对"像素级事后调整"的优越性。
"""

import cv2
import numpy as np

from .dcp import dehaze_dcp
from .improved import multifeature_sky_mask


def dehaze_postadjust(img_bgr, adjust_lambda=0.35, blur_sigma=3.0):
    """事后亮度调整版去雾。

    步骤：
        1) 常规DCP完整去雾得到J；
        2) 多特征识别天空掩码（与改进版共用识别模块，保证只对比"补偿方式"差异）；
        3) 天空区域内将J向大气光A方向做柔和混合（模拟事后亮度/色调调整）。

    Args:
        img_bgr: 雾天图像 BGR uint8。
        adjust_lambda: 事后调整强度，越大调整越明显。
        blur_sigma: 掩码平滑参数。

    Returns:
        去雾图像 uint8 BGR。
    """
    J, _, A, _ = dehaze_dcp(img_bgr)
    mask = multifeature_sky_mask(img_bgr)

    if mask.max() < 1:
        return J

    soft = cv2.GaussianBlur(mask.astype(np.float64), (0, 0), sigmaX=blur_sigma)
    soft = np.clip(soft, 0.0, 1.0)[..., np.newaxis]

    Jf = J.astype(np.float64)
    blended = 0.65 * Jf + 0.35 * np.clip(A, 0, 255)
    out = (1.0 - soft) * Jf + soft * blended
    return np.clip(out, 0, 255).astype(np.uint8)