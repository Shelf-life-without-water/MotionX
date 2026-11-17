import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim
import cv2
import torch
import torch.nn as nn
_SSIM_CONV3D = None

def _get_ssim_conv3d(device):
    global _SSIM_CONV3D
    if _SSIM_CONV3D is None or _SSIM_CONV3D.weight.device != device:
        k = cv2.getGaussianKernel(11, 1.5)
        window = np.outer(k, k.T)
        k3 = cv2.getGaussianKernel(11, 1.5)
        kernel = torch.tensor(np.stack([window * v for v in k3], axis=0))
        conv = nn.Conv3d(1, 1, (11, 11, 11), stride=1, padding=(5, 5, 5), bias=False, padding_mode='replicate')
        conv.weight.requires_grad = False
        conv.weight[0, 0, :, :, :] = kernel
        _SSIM_CONV3D = conv.to(device)
    return _SSIM_CONV3D

def _gauss3d(img, conv3d):
    return conv3d(img.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)

def calc_ssim_3d(img1, img2, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    conv3d = _get_ssim_conv3d(device)
    img1 = np.asarray(img1).astype(np.float64)
    img2 = np.asarray(img2).astype(np.float64)
    max_value = 1.0 if img1.max() <= 1 else 255.0
    c1 = (0.01 * max_value) ** 2
    c2 = (0.03 * max_value) ** 2
    t1 = torch.tensor(img1).float().to(device)
    t2 = torch.tensor(img2).float().to(device)
    with torch.no_grad():
        mu1 = _gauss3d(t1, conv3d)
        mu2 = _gauss3d(t2, conv3d)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu12 = mu1 * mu2
        sig1 = _gauss3d(t1 ** 2, conv3d) - mu1_sq
        sig2 = _gauss3d(t2 ** 2, conv3d) - mu2_sq
        sig12 = _gauss3d(t1 * t2, conv3d) - mu12
        smap = (2 * mu12 + c1) * (2 * sig12 + c2) / ((mu1_sq + mu2_sq + c1) * (sig1 + sig2 + c2))
    return float(smap.mean())

def calc_psnr_rgb(img1, img2):
    return sk_psnr(img2, img1, data_range=255)

def to_uint8(arr_01):
    return (np.clip(arr_01, 0, 1) * 255).round().astype(np.uint8)

def ecc_align(deblurred, gt):
    z = deblurred.astype(np.float32)
    x = gt.astype(np.float32)
    denom = float(np.sum(z * z))
    scale = float(np.sum(x * z)) / denom if denom > 1e-12 else 1.0
    zs = scale * z
    warp_mode = cv2.MOTION_HOMOGRAPHY
    warp_matrix = np.eye(3, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 0)
    try:
        gray_x = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        gray_zs = cv2.cvtColor(zs, cv2.COLOR_RGB2GRAY)
        cc, warp_matrix = cv2.findTransformECC(gray_x, gray_zs, warp_matrix, warp_mode, criteria, inputMask=None, gaussFiltSize=5)
    except cv2.error:
        return (zs, x, np.ones_like(x, dtype='float32'))
    target_shape = x.shape
    zr = cv2.warpPerspective(zs, warp_matrix, (target_shape[1], target_shape[0]), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    cr = cv2.warpPerspective(np.ones_like(zs, dtype='float32'), warp_matrix, (target_shape[1], target_shape[0]), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    zr = zr * cr
    xr = x * cr
    return (zr, xr, cr)

def calc_psnr_masked(img_true, img_test, mask, data_range=1.0):
    err = np.sum((img_true - img_test) ** 2, dtype=np.float64) / np.sum(mask)
    return 10 * np.log10(data_range ** 2 / err)

def calc_ssim_masked(img_true, img_test, mask, data_range=1.0):
    _, ssim_map = sk_ssim(img_true, img_test, multichannel=True, gaussian_weights=True, use_sample_covariance=False, data_range=data_range, full=True, channel_axis=2)
    ssim_map = ssim_map * mask
    r = int(3.5 * 1.5 + 0.5)
    pad = (2 * r + 1 - 1) // 2
    ssim_crop = ssim_map[pad:-pad, pad:-pad, :]
    mask_crop = mask[pad:-pad, pad:-pad, :]
    ssim = ssim_crop.sum(axis=0).sum(axis=0) / mask_crop.sum(axis=0).sum(axis=0).clip(min=1e-10)
    return float(np.mean(ssim))
