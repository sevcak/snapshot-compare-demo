import io
import base64
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import cv2
from pixelmatch.contrib.PIL import pixelmatch
from skimage.metrics import structural_similarity as ssim
from dataclasses import dataclass, asdict
from typing import Optional, List

@dataclass
class MetricResult:
    """Result of a single comparison metric (Pixelmatch, GMSM, SSIM, or Hybrid).

    Attributes:
        score: Metric-specific score. Differing pixel count for Pixelmatch,
            worst-patch deviation for GMSM, worst-patch similarity for SSIM.
            Unused (None) for the Hybrid metric.
        diff_image: Base64-encoded PNG data URI of the visual diff/heatmap for this metric.
        passed: Whether this metric's score satisfied its configured threshold.
        flat_diff_pixels: Number of Pixelmatch-flagged pixels classified as flat
            color shifts rather than edges. Only populated for the Hybrid metric.
    """
    score: Optional[float] = None
    diff_image: Optional[str] = None
    passed: Optional[bool] = None
    flat_diff_pixels: Optional[int] = None # For hybrid

@dataclass
class Verdicts:
    """Pass/fail verdicts for each pipeline stage plus the final combined verdict.

    Attributes:
        pixelmatch_only: Result of the Pixelmatch threshold check alone.
        gmsm_only: Result of the GMSM threshold check, or None if the stage was skipped.
        ssim_only: Result of the SSIM threshold check, or None if the stage was skipped.
        hybrid_only: Result of the Hybrid metric check, or None if the stage was skipped.
        combined: Final pass/fail verdict for the comparison, combining all
            stages that were actually executed.
    """
    pixelmatch_only: bool = False
    gmsm_only: Optional[bool] = None
    ssim_only: Optional[bool] = None
    hybrid_only: Optional[bool] = None
    combined: bool = False

@dataclass
class ComparisonResult:
    """Full output of compare_images.

    Attributes:
        baseline_image: Base64-encoded PNG data URI of the baseline image, after alignment and cropping.
        current_image: Base64-encoded PNG data URI of the current image, after alignment and cropping.
        pixelmatch: Pixelmatch stage result. Always populated.
        gmsm: GMSM stage result, or None if skipped via early_exit.
        ssim: SSIM stage result, or None if skipped via early_exit.
        hybrid: Hybrid stage result, or None if skipped via early_exit.
        verdicts: Pass/fail verdicts for each executed stage and the final combined verdict.
    """
    baseline_image: str
    current_image: str
    pixelmatch: MetricResult
    gmsm: Optional[MetricResult]
    ssim: Optional[MetricResult]
    hybrid: Optional[MetricResult]
    verdicts: Verdicts


def crop_to_content(img1, img2):
    """Crops both images to the union bounding box of their non-empty content.

    Empty content is defined as purely white (255, 255, 255) pixels, or fully
    transparent pixels (alpha=0) when an alpha channel is present. Cropping
    both images to the same box keeps unrelated whitespace/padding from
    affecting downstream comparisons.

    Args:
        img1: First PIL Image (e.g. the baseline image).
        img2: Second PIL Image (e.g. the current image), same size as img1.

    Returns:
        A tuple (img1_cropped, img2_cropped) both cropped to the same bounding
        box. If no content is found in either image, the original images are
        returned unchanged.
    """
    arr1 = np.array(img1)
    arr2 = np.array(img2)
    
    def get_mask(arr):
        if arr.shape[2] == 4:
            alpha_mask = arr[..., 3] > 0
            color_mask = np.any(arr[..., :3] < 255, axis=2)
            return alpha_mask & color_mask
        else:
            return np.any(arr < 255, axis=2)

    mask1 = get_mask(arr1)
    mask2 = get_mask(arr2)
    
    union_mask = mask1 | mask2
    
    coords = np.argwhere(union_mask)
    if coords.size == 0:
        return img1, img2
    
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    
    box = (int(x_min), int(y_min), int(x_max) + 1, int(y_max) + 1)
    return img1.crop(box), img2.crop(box)

def get_worst_patch_score(metric_map, patch_size=64, find_min=True):
    """Reduces a per-pixel metric map to a single "worst patch" score.

    Splits metric_map into patch_size x patch_size blocks, averages each
    block, and returns the single best/worst block mean. This surfaces
    localized regressions that a simple global mean would average away.

    Args:
        metric_map: 2D numpy array of per-pixel metric values (e.g. an SSIM or GMS map).
        patch_size: Side length, in pixels, of the square blocks used to aggregate metric_map.
        find_min: If True, returns the minimum block mean (for metrics where
            lower is worse, e.g. SSIM). If False, returns the maximum block
            mean (for metrics where higher is worse, e.g. GMSM deviation).
            Blocks added via padding are filled with the "best possible" value
            (1.0 if find_min else 0.0) so padding never wins as the worst block.

    Returns:
        The worst block mean as a float.
    """
    h, w = metric_map.shape
    
    # Calculate padding needed
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    
    # Pad with the "best" possible value so padded areas don't affect the worst score
    # For SSIM (find_min=True), best is 1.0. For GMS (find_min=False), best is 0.0.
    pad_value = 1.0 if find_min else 0.0
    padded_map = np.pad(metric_map, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=pad_value)
    
    new_h, new_w = padded_map.shape
    
    # Reshape into blocks: (num_blocks_y, patch_size, num_blocks_x, patch_size)
    blocks = padded_map.reshape(new_h // patch_size, patch_size, new_w // patch_size, patch_size)
    
    # Calculate mean over the patch dimensions (axis 1 and 3)
    block_means = blocks.mean(axis=(1, 3))
    
    if find_min:
        return float(np.min(block_means))
    else:
        return float(np.max(block_means))

def encode_image(img_obj):
    """Encodes an image as a base64 PNG string.

    Args:
        img_obj: A PIL Image, or a numpy array (converted to a PIL Image first).

    Returns:
        The PNG-encoded image data as a base64 string (without the
        "data:image/png;base64," prefix).
    """
    buffer = io.BytesIO()
    if isinstance(img_obj, np.ndarray):
        img_obj = Image.fromarray(img_obj)
    img_obj.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def align_images(baseline_img, current_img, max_shift=5):
    """Aligns current_img to baseline_img to compensate for small pixel shifts.

    Uses OpenCV template matching: a max_shift-pixel border is cropped from
    baseline_img to build a template, which is then matched against
    current_img to find the best-aligning (dx, dy) offset. This helps ignore
    1-5 pixel shifts caused by OS rendering differences or inconsistent
    capture bounds.

    Args:
        baseline_img: Reference PIL Image to align against.
        current_img: PIL Image to be shifted/aligned to match baseline_img.
        max_shift: Maximum expected shift, in pixels, in any direction. Also
            the size of the border cropped from baseline_img before template matching.

    Returns:
        A PIL Image: current_img shifted by the detected offset, or the
        original current_img unchanged if no shift is detected, the images
        are too small (<= max_shift * 2 in either dimension), or the best
        match confidence is below 0.5 (images too different to align reliably).
    """
    base_np = np.array(baseline_img)
    curr_np = np.array(current_img)
    
    # Convert to grayscale for template matching
    base_gray = cv2.cvtColor(base_np, cv2.COLOR_RGBA2GRAY)
    curr_gray = cv2.cvtColor(curr_np, cv2.COLOR_RGBA2GRAY)
    
    h, w = base_gray.shape
    if h <= max_shift * 2 or w <= max_shift * 2:
        return current_img
        
    template = base_gray[max_shift:h-max_shift, max_shift:w-max_shift]
    res = cv2.matchTemplate(curr_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    
    # If the images are completely different, don't align
    if max_val < 0.5:
        return current_img
        
    dx = max_loc[0] - max_shift
    dy = max_loc[1] - max_shift
    
    if dx != 0 or dy != 0:
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        aligned_np = cv2.warpAffine(curr_np, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return Image.fromarray(aligned_np)
        
    return current_img

def compare_images(baseline_bytes: bytes, current_bytes: bytes, pm_threshold: float = 0.1, pm_allowed: int = 0, gmsm_threshold: float = 0.05, ssim_threshold: float = 0.95, smoothing_radius: int = 11, patch_size: int = 32, early_exit: bool = False):
    """Runs the full visual regression comparison pipeline on two images.

    Compares baseline_bytes and current_bytes through up to four stages -
    Pixelmatch, GMSM, SSIM, and a gradient-masked Hybrid metric - after
    aligning and cropping both images to their shared content. Each stage
    after Pixelmatch only runs if the previous stage didn't already produce a
    definitive result under early_exit, allowing cheap early termination.

    Args:
        baseline_bytes: Raw bytes of the baseline/expected image (any Pillow-readable format).
        current_bytes: Raw bytes of the current/actual image (any Pillow-readable format).
        pm_threshold: Pixelmatch per-pixel color matching threshold (0-1).
            Lower values are more sensitive to color differences.
        pm_allowed: Maximum number of differing pixels (per Pixelmatch) that
            are still considered a pass.
        gmsm_threshold: Maximum allowed GMSM worst-patch deviation (0-1, lower
            is stricter) for the GMSM stage to pass.
        ssim_threshold: Minimum required SSIM worst-patch score (0-1, higher
            is stricter) for the SSIM stage to pass.
        smoothing_radius: Gaussian blur radius, in pixels, applied before
            GMSM/SSIM to reduce sensitivity to sub-pixel rendering noise.
            Rounded up to the next odd number; set to 0 to disable blurring.
        patch_size: Side length, in pixels, of the blocks used to compute the
            worst-patch GMSM/SSIM scores (see get_worst_patch_score).
        early_exit: If True, skips subsequent stages as soon as a stage's
            result already determines the final verdict (Pixelmatch pass,
            GMSM fail, or SSIM fail), leaving the corresponding
            ComparisonResult fields as None.

    Returns:
        A ComparisonResult containing the aligned/cropped baseline and
        current images, a MetricResult per stage (None for any stage skipped
        via early_exit), and the combined Verdicts.
    """
    baseline_img = Image.open(io.BytesIO(baseline_bytes)).convert("RGBA")
    current_img = Image.open(io.BytesIO(current_bytes)).convert("RGBA")
    
    # Ensure dimensions match for the PoC
    if baseline_img.size != current_img.size:
        current_img = current_img.resize(baseline_img.size)

    # 0. Image Alignment (Template Matching)
    current_img = align_images(baseline_img, current_img)

    # 1. Bounding Box Cropping
    baseline_img, current_img = crop_to_content(baseline_img, current_img)

    # 2. Pixelmatch
    diff_img = Image.new("RGBA", baseline_img.size)
    # includeAA ignores anti-aliasing pixels
    pixelmatch_score = pixelmatch(baseline_img, current_img, diff_img, threshold=pm_threshold, includeAA=True)
    pixelmatch_b64 = encode_image(diff_img)
    pm_pass = pixelmatch_score <= pm_allowed
    
    pm_result = MetricResult(
        score=pixelmatch_score, 
        diff_image=f"data:image/png;base64,{pixelmatch_b64}", 
        passed=pm_pass
    )
    verdicts = Verdicts(pixelmatch_only=pm_pass)
    
    result = ComparisonResult(
        baseline_image=f"data:image/png;base64,{encode_image(baseline_img)}",
        current_image=f"data:image/png;base64,{encode_image(current_img)}",
        pixelmatch=pm_result,
        gmsm=None,
        ssim=None,
        hybrid=None,
        verdicts=verdicts
    )

    if early_exit and pm_pass:
        result.verdicts.combined = True
        return result
        
    # Pre-process for GMSM & SSIM (grayscale)
    baseline_cv = cv2.cvtColor(np.array(baseline_img), cv2.COLOR_RGBA2GRAY)
    current_cv = cv2.cvtColor(np.array(current_img), cv2.COLOR_RGBA2GRAY)
    
    # Apply Gaussian Blur if smoothing_radius > 0 (for SSIM and GMSM)
    baseline_blur = baseline_cv
    current_blur = current_cv
    if smoothing_radius > 0:
        # Ensure radius is odd
        r = smoothing_radius if smoothing_radius % 2 != 0 else smoothing_radius + 1
        baseline_blur = cv2.GaussianBlur(baseline_cv, (r, r), 0)
        current_blur = cv2.GaussianBlur(current_cv, (r, r), 0)
        
    # 3. GMSM
    gmsm_score, gmsm_heatmap = run_gmsm(baseline_blur, current_blur, patch_size=patch_size)
    gmsm_b64 = encode_image(gmsm_heatmap)
    gmsm_pass = gmsm_score <= gmsm_threshold
    
    result.gmsm = MetricResult(
        score=gmsm_score, 
        diff_image=f"data:image/png;base64,{gmsm_b64}", 
        passed=gmsm_pass
    )
    result.verdicts.gmsm_only = gmsm_pass
    
    if early_exit and not gmsm_pass:
        result.verdicts.combined = False
        return result
        
    # 4. SSIM
    ssim_score, ssim_heatmap = run_ssim(baseline_blur, current_blur, patch_size=patch_size)
    ssim_b64 = encode_image(ssim_heatmap)
    ssim_pass = ssim_score >= ssim_threshold
    
    result.ssim = MetricResult(
        score=ssim_score, 
        diff_image=f"data:image/png;base64,{ssim_b64}", 
        passed=ssim_pass
    )
    result.verdicts.ssim_only = ssim_pass
    
    if early_exit and not ssim_pass:
        result.verdicts.combined = False
        return result
        
    # 5. Hybrid Metric (Gradient-Masked Pixelmatch) MUST use unblurred gradients
    mag_base = get_gradient_magnitude(baseline_cv.astype(np.float32))
    mag_curr = get_gradient_magnitude(current_cv.astype(np.float32))
    max_mag = np.maximum(mag_base, mag_curr)
    
    diff_np = np.array(diff_img)
    # Default pixelmatch diff color is (255, 0, 0, 255)
    is_diff = (diff_np[:, :, 0] == 255) & (diff_np[:, :, 1] == 0) & (diff_np[:, :, 2] == 0) & (diff_np[:, :, 3] == 255)
    
    diff_mags = max_mag[is_diff]
    flat_diff_pixels = int(np.sum(diff_mags < 10))
    total_diff_pixels = len(diff_mags)
    
    # If the number of flat diffs is very small or it's a tiny percentage of the total diff (noise)
    ratio = flat_diff_pixels / total_diff_pixels if total_diff_pixels > 0 else 0
    hybrid_pass = flat_diff_pixels <= pm_allowed or ratio < 0.1
    
    # Generate Hybrid Heatmap (Yellow for edges/noise, Red for real color shifts)
    hybrid_diff_np = diff_np.copy()
    edge_mask = is_diff & (max_mag >= 10)
    hybrid_diff_np[edge_mask] = [255, 255, 0, 255]
    hybrid_b64 = encode_image(hybrid_diff_np)
    
    result.hybrid = MetricResult(
        flat_diff_pixels=flat_diff_pixels, 
        diff_image=f"data:image/png;base64,{hybrid_b64}", 
        passed=hybrid_pass
    )
    result.verdicts.hybrid_only = hybrid_pass
    result.verdicts.combined = gmsm_pass and ssim_pass and hybrid_pass
    
    return result
    


def get_gradient_magnitude(img):
    """Computes per-pixel gradient magnitude using a Prewitt filter.

    Args:
        img: 2D numpy array (grayscale image) with float-compatible values.

    Returns:
        A 2D numpy array, same shape as img, containing the gradient
        magnitude (sqrt(grad_x**2 + grad_y**2)) at each pixel.
    """
    hx = np.array([[1/3, 0, -1/3], [1/3, 0, -1/3], [1/3, 0, -1/3]], dtype=np.float32)
    hy = hx.T
    grad_x = cv2.filter2D(img, -1, hx, borderType=cv2.BORDER_REPLICATE)
    grad_y = cv2.filter2D(img, -1, hy, borderType=cv2.BORDER_REPLICATE)
    return np.sqrt(grad_x**2 + grad_y**2)

def run_gmsm(img1, img2, patch_size=32):
    """Computes the Gradient Magnitude Similarity Mean (GMSM) between two images.

    Args:
        img1: First grayscale image as a numpy array (e.g. baseline).
        img2: Second grayscale image as a numpy array (e.g. current), same shape as img1.
        patch_size: Side length, in pixels, of the blocks used to compute the
            worst-patch score (see get_worst_patch_score).

    Returns:
        A tuple (gmsm_score, heatmap):
            gmsm_score: Worst-patch deviation (1 - GMS) as a float; 0 means
                identical structure, higher means more structural difference.
            heatmap: RGB numpy array visualizing the deviation with a JET colormap.
    """
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    
    # Gradient magnitude
    mag1 = get_gradient_magnitude(img1)
    mag2 = get_gradient_magnitude(img2)
    
    # GMS (Gradient Magnitude Similarity)
    c = 170.0 # Constant from the original paper to ensure stability
    gms = (2 * mag1 * mag2 + c) / (mag1**2 + mag2**2 + c)
    
    # GMSM is now the max block mean (worst patch) of the deviation (1 - gms)
    gmsm_score = get_worst_patch_score(1 - gms, patch_size=patch_size, find_min=False)
    
    # To visualize structural differences, we invert the GMS map (1 = similar, 0 = different)
    # We want differences to be highlighted
    gms_diff = 1 - gms
    
    # Normalize to 0-255 for visualization
    gms_diff_normalized = cv2.normalize(gms_diff, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Apply a heatmap colormap (JET or INFERNO)
    heatmap = cv2.applyColorMap(gms_diff_normalized, cv2.COLORMAP_JET)
    
    # Convert BGR (OpenCV default) to RGB for PIL processing
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    return float(gmsm_score), heatmap_rgb

def run_ssim(img1, img2, patch_size=32):
    """Computes the Structural Similarity Index (SSIM) between two images.

    Args:
        img1: First grayscale image as a numpy array (e.g. baseline).
        img2: Second grayscale image as a numpy array (e.g. current), same shape as img1.
        patch_size: Side length, in pixels, of the blocks used to compute the
            worst-patch score (see get_worst_patch_score).

    Returns:
        A tuple (ssim_score, heatmap):
            ssim_score: Worst-patch SSIM value as a float in [-1, 1]; 1 means
                identical structure, lower means more structural difference.
            heatmap: RGB numpy array visualizing the per-pixel SSIM map with a
                VIRIDIS colormap.
    """
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    
    score, diff = ssim(img1, img2, full=True, data_range=255)
    
    # SSIM is now the min block mean (worst patch) instead of global mean
    patch_score = get_worst_patch_score(diff, patch_size=patch_size, find_min=True)
    
    # diff is between -1 and 1. Normalize to 0-1 for visualization
    diff_normalized = (diff + 1) / 2
    diff_normalized = (diff_normalized * 255).astype(np.uint8)
    
    heatmap = cv2.applyColorMap(diff_normalized, cv2.COLORMAP_VIRIDIS)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    return float(patch_score), heatmap_rgb

def apply_mock_difference(image_bytes: bytes, mock_type: str):
    """Applies a synthetic, known-type difference to an image for testing thresholds.

    Args:
        image_bytes: Raw bytes of the source image (any Pillow-readable
            format); converted to RGB before the mock difference is applied.
        mock_type: Which artificial difference to apply:
            "noise": adds Gaussian noise (std=5).
            "blur": applies a slight Gaussian blur (radius=0.5).
            "color": increases brightness by 3%.
            "shift": shifts the image 1 pixel down and 1 pixel right.
            "compression": re-encodes the image as JPEG at quality=40 to
                introduce compression artifacts.
            Any other value returns the image unchanged.

    Returns:
        PNG-encoded bytes of the modified image.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    if mock_type == "noise":
        # Add subtle Gaussian noise
        img_np = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 5, img_np.shape) # std=5
        noisy = np.clip(img_np + noise, 0, 255).astype(np.uint8)
        result = Image.fromarray(noisy)
        
    elif mock_type == "blur":
        # Slight Gaussian blur
        result = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        
    elif mock_type == "color":
        # 3% brightness increase
        enhancer = ImageEnhance.Brightness(img)
        result = enhancer.enhance(1.03)
        
    elif mock_type == "shift":
        # Shift image by 1 pixel to the right and down
        img_np = np.array(img)
        shifted = np.roll(img_np, 1, axis=0) # Shift down
        shifted = np.roll(shifted, 1, axis=1) # Shift right
        result = Image.fromarray(shifted)
        
    elif mock_type == "compression":
        # Introduce JPEG artifacts by saving at low quality
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=40)
        buffer.seek(0)
        result = Image.open(buffer)
        
    else:
        result = img

    # Convert back to bytes for the endpoint response
    out_buffer = io.BytesIO()
    result.save(out_buffer, format="PNG")
    return out_buffer.getvalue()
