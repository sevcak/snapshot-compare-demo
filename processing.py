import io
import base64
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import cv2
from pixelmatch.contrib.PIL import pixelmatch
from skimage.metrics import structural_similarity as ssim

def crop_to_content(img1, img2):
    """
    Finds the union bounding box of non-empty content in both images and crops them.
    Empty content is defined as purely white (255, 255, 255) or purely transparent (alpha=0).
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
    """
    Splits the metric map into patch_size x patch_size blocks,
    computes the mean of each block, and returns the minimum (or maximum) block mean.
    Uses padding if dimensions are not perfectly divisible.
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
    """Encodes a PIL Image or numpy array to a base64 string."""
    buffer = io.BytesIO()
    if isinstance(img_obj, np.ndarray):
        img_obj = Image.fromarray(img_obj)
    img_obj.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def align_images(baseline_img, current_img, max_shift=5):
    """
    Aligns current_img to baseline_img using template matching.
    Helps ignore 1-5 pixel shifts caused by OS rendering differences or capture bounds.
    Returns aligned current_img as a PIL Image.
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
    """
    Main comparison function that runs Pixelmatch, GMSM, and SSIM.
    Returns a dictionary with scores, verdicts, and base64 encoded result images.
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
    
    skipped_phases = []
    
    gmsm_score, gmsm_b64, gmsm_pass = None, None, None
    ssim_score, ssim_b64, ssim_pass = None, None, None
    flat_diff_pixels, hybrid_b64, hybrid_pass = None, None, None
    
    combined_pass = None

    if early_exit and pm_pass:
        skipped_phases = ["gmsm", "ssim", "hybrid"]
        combined_pass = True
    else:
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
        
        if early_exit and not gmsm_pass:
            skipped_phases = ["ssim", "hybrid"]
            combined_pass = False
        else:
            # 4. SSIM
            ssim_score, ssim_heatmap = run_ssim(baseline_blur, current_blur, patch_size=patch_size)
            ssim_b64 = encode_image(ssim_heatmap)
            ssim_pass = ssim_score >= ssim_threshold
            
            if early_exit and not ssim_pass:
                skipped_phases = ["hybrid"]
                combined_pass = False
            else:
                # Hybrid Metric (Gradient-Masked Pixelmatch) MUST use unblurred gradients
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
                
                combined_pass = pm_pass and gmsm_pass and ssim_pass and hybrid_pass
    
    # 6. Base images encoded for the frontend
    baseline_b64 = encode_image(baseline_img)
    current_b64 = encode_image(current_img)
    
    return {
        "baseline_image": f"data:image/png;base64,{baseline_b64}",
        "current_image": f"data:image/png;base64,{current_b64}",
        "skipped_phases": skipped_phases,
        "pixelmatch": {
            "score": pixelmatch_score,
            "diff_image": f"data:image/png;base64,{pixelmatch_b64}",
            "passed": pm_pass
        },
        "gmsm": {
            "score": gmsm_score,
            "diff_image": f"data:image/png;base64,{gmsm_b64}" if gmsm_b64 else None,
            "passed": gmsm_pass
        } if "gmsm" not in skipped_phases else None,
        "ssim": {
            "score": ssim_score,
            "diff_image": f"data:image/png;base64,{ssim_b64}" if ssim_b64 else None,
            "passed": ssim_pass
        } if "ssim" not in skipped_phases else None,
        "hybrid": {
            "flat_diff_pixels": flat_diff_pixels,
            "diff_image": f"data:image/png;base64,{hybrid_b64}" if hybrid_b64 else None,
            "passed": hybrid_pass
        } if "hybrid" not in skipped_phases else None,
        "verdicts": {
            "pixelmatch_only": pm_pass,
            "gmsm_only": gmsm_pass,
            "ssim_only": ssim_pass,
            "hybrid_only": hybrid_pass,
            "combined": combined_pass
        }
    }

def get_gradient_magnitude(img):
    """
    Helper function to calculate gradient magnitude using a Prewitt filter.
    img: 2D numpy array.
    """
    hx = np.array([[1/3, 0, -1/3], [1/3, 0, -1/3], [1/3, 0, -1/3]], dtype=np.float32)
    hy = hx.T
    grad_x = cv2.filter2D(img, -1, hx, borderType=cv2.BORDER_REPLICATE)
    grad_y = cv2.filter2D(img, -1, hy, borderType=cv2.BORDER_REPLICATE)
    return np.sqrt(grad_x**2 + grad_y**2)

def run_gmsm(img1, img2, patch_size=32):
    """
    Computes the GMSM metric and returns the score and a colored heatmap.
    img1, img2: Grayscale images as numpy arrays.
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
    """
    Computes SSIM and returns the score and a colored heatmap.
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
    """
    Applies a mock difference to an image.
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
