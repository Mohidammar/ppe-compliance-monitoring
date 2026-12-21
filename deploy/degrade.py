"""
Image degradations for the stress-test set and the fixes for them (D2 task 3).

All degradations are deterministic given the seed, so the stress set can be rebuilt exactly.

  low_light    darken (x0.25 brightness, gamma 1.6) + sensor noise that grows in the dark
  motion_blur  linear blur kernel, length 15 px at 640-scale, random angle
  noise        additive Gaussian noise, sigma 25 (8-bit)

Fixes (test-time, no retraining):
  enhance_low_light  gamma lift + CLAHE on the L channel (LAB) + light denoise
  deblur             unsharp mask
  denoise            fast non-local means
"""
import cv2
import numpy as np

CONDITIONS = ("low_light", "motion_blur", "noise")


def low_light(img, rng, factor=0.25, gamma=1.6, noise_sigma=6):
    x = img.astype(np.float32) / 255.0
    x = np.power(x, gamma) * factor
    x = x * 255.0 + rng.normal(0, noise_sigma, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def motion_blur(img, rng, length=15):
    L = max(3, int(round(length * max(img.shape[:2]) / 640)) | 1)
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0
    angle = float(rng.uniform(0, 180))
    M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, M, (L, L))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k)


def noise(img, rng, sigma=25):
    x = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


DEGRADE = {"low_light": low_light, "motion_blur": motion_blur, "noise": noise}


def enhance_low_light(img, clip=3.0, tiles=8):
    # 1) gamma lift chosen from the frame's own brightness (dark frames get more lift)
    mean = img.mean() / 255.0
    g = float(np.clip(np.log(0.45) / np.log(max(mean, 1e-3)), 0.4, 1.0))
    lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)], np.uint8)
    x = cv2.LUT(img, lut)
    # 2) local contrast on lightness only, so colours (hi-vis yellow/orange) are not shifted
    lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(l)
    x = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    # 3) the lift amplifies sensor noise; a small bilateral filter keeps edges
    return cv2.bilateralFilter(x, 5, 30, 5)


def deblur(img, amount=1.5, sigma=3):
    soft = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, soft, -amount, 0)


def denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)


FIX = {"low_light": enhance_low_light, "motion_blur": deblur, "noise": denoise}


def is_dark(img, threshold=70):
    """Cheap trigger for the live pipeline: mean grey level of a downscaled frame."""
    small = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) < threshold
