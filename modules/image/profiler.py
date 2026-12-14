import math
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import cv2
import numpy as np
from PIL import Image

def compute_laplacian_variance(img_bgr: np.ndarray) -> float:
    """
    Computes Laplacian variance as an objective measure of image focus/sharpness.
    Values < 100.0 generally indicate noticeable blur.
    """
    if len(img_bgr.shape) == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def _to_gray_uint8(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a grayscale/BGR/BGRA array of any common dtype to uint8 gray."""
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("A non-empty image is required for quality assessment.")
    if image_bgr.ndim == 2:
        gray = image_bgr
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("Quality assessment expects grayscale, BGR, or BGRA image data.")
    if gray.dtype == np.uint8:
        return gray
    if gray.dtype == np.uint16:
        return np.round(gray.astype(np.float32) / 257.0).astype(np.uint8)
    values = gray.astype(np.float32)
    peak = float(np.max(values, initial=0.0))
    if peak <= 1.5:
        values *= 255.0
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _recommended_stage_order(is_noisy: bool, is_blurry: bool, exposure_status: str) -> List[str]:
    """Map blind IQA diagnostics to a dynamically ordered restoration stage list."""
    if exposure_status == "underexposed" and is_noisy:
        # Neural tone recovery first; CLAHE clip is damped (<= 2.0) by the
        # caller so shadow grain is not amplified before denoising.
        return ["neural_restore", "denoise", "clahe_tone", "sharpen"]
    if is_noisy and is_blurry:
        # Denoise before sharpening so sensor noise is never amplified.
        return ["denoise", "neural_restore", "sharpen", "color_grade"]
    if not is_noisy and not is_blurry and exposure_status == "balanced":
        return ["color_grade", "micro_sharpen"]
    if is_noisy:
        # Sharpen only after denoise + neural restore have removed the
        # sensor noise it would otherwise amplify.
        return ["denoise", "neural_restore", "sharpen", "color_grade"]
    if exposure_status == "underexposed":
        if is_blurry:
            return ["neural_restore", "clahe_tone", "sharpen", "color_grade"]
        return ["neural_restore", "clahe_tone", "color_grade"]
    if is_blurry:
        return ["neural_restore", "sharpen", "color_grade"]
    return ["color_grade", "micro_sharpen"]


def assess_image_quality(image_bgr: np.ndarray) -> Dict[str, Any]:
    """Fast deterministic blind IQA diagnostics for one BGR/gray image.

    Exposure/percentile statistics are computed over a deterministic
    stride-sampled luma view (longest edge capped at ~512 samples), while
    noise and blur are measured at native resolution on a centered patch of
    at most 256x256 pixels. That keeps the assessment in the low-millisecond
    range even on 1080p inputs instead of filtering every pixel.

    Noise uses a MAD estimator over the Immerkaer high-pass residual
    (kernel response std is 6x the pixel noise std for iid Gaussian noise).
    Blur uses the Laplacian variance normalized by Sobel edge energy,
    measured after an edge-preserving bilateral pass so sensor noise does
    not masquerade as sharpness.
    """
    gray = _to_gray_uint8(image_bgr)
    height, width = gray.shape[:2]
    channels = 1 if image_bgr.ndim == 2 else int(image_bgr.shape[2])

    # --- Exposure / dynamic range on a deterministic luma subsample ---
    step = max(1, int(math.ceil(max(height, width) / 512)))
    sampled = gray[::step, ::step] if step > 1 else gray
    mean_luma = float(np.mean(sampled))
    p5, p95 = np.percentile(sampled, [5, 95])
    dynamic_range = float(p95 - p5)
    shadow_ratio = float(np.mean(sampled < 40))
    highlight_ratio = float(np.mean(sampled > 220))
    if mean_luma < 75.0 or (mean_luma < 90.0 and shadow_ratio > 0.30):
        exposure_status = "underexposed"
    elif mean_luma > 185.0 and highlight_ratio > 0.20:
        exposure_status = "overexposed"
    else:
        exposure_status = "balanced"

    # --- Noise + blur on a centered native-resolution patch ---
    patch_size = min(height, width, 256)
    y0 = (height - patch_size) // 2
    x0 = (width - patch_size) // 2
    patch = gray[y0:y0 + patch_size, x0:x0 + patch_size]

    noise_sigma = 0.0
    if patch_size >= 3:
        kernel = np.array(
            [[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32
        )
        residual = cv2.filter2D(patch.astype(np.float32), -1, kernel)
        residual_median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - residual_median)))
        noise_sigma = float(1.4826 * mad / 6.0)
    is_noisy = bool(noise_sigma > 5.0)

    smoothed = (
        cv2.bilateralFilter(patch, d=9, sigmaColor=75.0, sigmaSpace=75.0)
        if patch_size >= 5
        else patch
    )
    laplacian_variance = float(cv2.Laplacian(smoothed, cv2.CV_64F).var())
    sobel_x = cv2.Sobel(smoothed, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(smoothed, cv2.CV_64F, 0, 1, ksize=3)
    edge_energy = float(np.mean(sobel_x * sobel_x + sobel_y * sobel_y))
    blur_score = laplacian_variance / (edge_energy + 1e-6) if edge_energy > 0 else 0.0
    is_blurry = bool(blur_score < 0.04)

    stage_order = _recommended_stage_order(is_noisy, is_blurry, exposure_status)
    damped_clahe = exposure_status == "underexposed" and is_noisy
    clahe_clip_limit = 2.0 if damped_clahe else 3.0

    return {
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "blur_score": round(float(blur_score), 6),
        "is_blurry": is_blurry,
        "laplacian_variance": round(float(laplacian_variance), 4),
        "sharpness": round(float(laplacian_variance), 4),
        "edge_energy": round(float(edge_energy), 4),
        "noise_sigma": round(float(noise_sigma), 4),
        "is_noisy": is_noisy,
        "exposure_status": exposure_status,
        "mean_luma": round(float(mean_luma), 4),
        "dynamic_range_p95_p5": round(float(dynamic_range), 4),
        "shadow_ratio": round(float(shadow_ratio), 4),
        "highlight_ratio": round(float(highlight_ratio), 4),
        "recommended_stage_order": stage_order,
        "clahe_clip_limit": clahe_clip_limit,
        "recommended_clahe_clip_limit": clahe_clip_limit,
    }


def profile_image(image_path: Path, blur_threshold: float = 100.0) -> Dict[str, Any]:
    """
    Inspects a single image for resolution, color channels, bit depth, sharpness,
    and corruption.
    """
    file_size = image_path.stat().st_size
    if file_size == 0:
        return {
            "path": str(image_path),
            "filename": image_path.name,
            "corrupted": True,
            "error": "Zero byte file",
            "file_size": 0,
        }

    # PIL verification test for truncated/corrupt byte sequence
    try:
        with Image.open(image_path) as pil_img:
            pil_img.verify()
    except Exception as e:
        return {
            "path": str(image_path),
            "filename": image_path.name,
            "corrupted": True,
            "error": f"Corrupt image structure: {str(e)}",
            "file_size": file_size,
        }

    # OpenCV decode
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return {
            "path": str(image_path),
            "filename": image_path.name,
            "corrupted": True,
            "error": "Failed to decode raster array with OpenCV",
            "file_size": file_size,
        }

    shape = img.shape
    height = shape[0]
    width = shape[1]
    channels = shape[2] if len(shape) > 2 else 1
    aspect_ratio = round(width / height, 3) if height > 0 else 0.0

    # Color space & bit depth
    dtype = str(img.dtype)
    bit_depth = 16 if "16" in dtype else 8

    color_space = "GRAY"
    if channels == 3:
        color_space = "RGB"
    elif channels == 4:
        color_space = "RGBA"

    sharpness = compute_laplacian_variance(img)
    is_blurry = sharpness < blur_threshold

    return {
        "path": str(image_path),
        "filename": image_path.name,
        "width": width,
        "height": height,
        "channels": channels,
        "aspect_ratio": aspect_ratio,
        "color_space": color_space,
        "bit_depth": bit_depth,
        "laplacian_variance": round(sharpness, 2),
        "is_blurry": is_blurry,
        "corrupted": False,
        "file_size": file_size,
    }

def profile_image_dataset(image_paths: List[Path], blur_threshold: float = 100.0) -> Dict[str, Any]:
    """
    Profiles an entire visual dataset, aggregating statistics:
    - total images, corrupt count, blurry count
    - resolution distributions
    - aspect ratio breakdown
    - average sharpness
    """
    profiles: List[Dict[str, Any]] = []
    total = len(image_paths)
    corrupted_count = 0
    blurry_count = 0
    resolutions = {}
    total_sharpness = 0.0
    valid_count = 0

    for path in image_paths:
        prof = profile_image(path, blur_threshold=blur_threshold)
        profiles.append(prof)
        if prof.get("corrupted", False):
            corrupted_count += 1
        else:
            valid_count += 1
            if prof.get("is_blurry", False):
                blurry_count += 1
            total_sharpness += prof.get("laplacian_variance", 0.0)
            res_key = f"{prof.get('width')}x{prof.get('height')}"
            resolutions[res_key] = resolutions.get(res_key, 0) + 1

    avg_sharpness = round(total_sharpness / valid_count, 2) if valid_count > 0 else 0.0

    return {
        "total_images": total,
        "valid_images": valid_count,
        "corrupted_images": corrupted_count,
        "blurry_images": blurry_count,
        "average_sharpness": avg_sharpness,
        "resolution_distribution": resolutions,
        "sample_profiles": profiles[:50],  # preview top 50
    }

class ImageProfiler:
    @staticmethod
    def profile(image_paths: List[Path], blur_threshold: float = 100.0) -> Dict[str, Any]:
        return profile_image_dataset(image_paths, blur_threshold=blur_threshold)

    @staticmethod
    def assess(image_bgr: np.ndarray) -> Dict[str, Any]:
        return assess_image_quality(image_bgr)
