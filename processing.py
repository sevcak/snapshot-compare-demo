import io
import base64
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import cv2
from pixelmatch.contrib.PIL import pixelmatch

def encode_image(img_obj):
    """Encodes a PIL Image or numpy array to a base64 string."""
    buffer = io.BytesIO()
    if isinstance(img_obj, np.ndarray):
        img_obj = Image.fromarray(img_obj)
    img_obj.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def compare_images(baseline_bytes: bytes, current_bytes: bytes, pm_threshold: float = 0.1, pm_allowed: int = 0, gmsd_threshold: float = 0.05):
    """
    Main comparison function that runs both Pixelmatch and GMSD.
    Returns a dictionary with scores, verdicts, and base64 encoded result images.
    """
    baseline_img = Image.open(io.BytesIO(baseline_bytes)).convert("RGBA")
    current_img = Image.open(io.BytesIO(current_bytes)).convert("RGBA")
    
    # Ensure dimensions match for the PoC
    if baseline_img.size != current_img.size:
        current_img = current_img.resize(baseline_img.size)

    # 1. Pixelmatch
    diff_img = Image.new("RGBA", baseline_img.size)
    # includeAA ignores anti-aliasing pixels
    pixelmatch_score = pixelmatch(baseline_img, current_img, diff_img, threshold=pm_threshold, includeAA=True)
    pixelmatch_b64 = encode_image(diff_img)
    
    # 2. GMSD
    baseline_cv = cv2.cvtColor(np.array(baseline_img), cv2.COLOR_RGBA2GRAY)
    current_cv = cv2.cvtColor(np.array(current_img), cv2.COLOR_RGBA2GRAY)
    
    gmsd_score, gmsd_heatmap = run_gmsd(baseline_cv, current_cv)
    gmsd_b64 = encode_image(gmsd_heatmap)
    
    # 3. Verdicts
    pm_pass = pixelmatch_score <= pm_allowed
    gmsd_pass = gmsd_score <= gmsd_threshold
    combined_pass = pm_pass or gmsd_pass
    
    # 4. Base images encoded for the frontend
    baseline_b64 = encode_image(baseline_img)
    current_b64 = encode_image(current_img)
    
    return {
        "baseline_image": f"data:image/png;base64,{baseline_b64}",
        "current_image": f"data:image/png;base64,{current_b64}",
        "pixelmatch": {
            "score": pixelmatch_score,
            "diff_image": f"data:image/png;base64,{pixelmatch_b64}",
            "passed": pm_pass
        },
        "gmsd": {
            "score": gmsd_score,
            "diff_image": f"data:image/png;base64,{gmsd_b64}",
            "passed": gmsd_pass
        },
        "verdicts": {
            "pixelmatch_only": pm_pass,
            "gmsd_only": gmsd_pass,
            "combined": combined_pass
        }
    }

def run_gmsd(img1, img2):
    """
    Computes the GMSD metric and returns the score and a colored heatmap.
    img1, img2: Grayscale images as numpy arrays.
    """
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    
    # Prewitt filter for gradient
    hx = np.array([[1/3, 0, -1/3], [1/3, 0, -1/3], [1/3, 0, -1/3]], dtype=np.float32)
    hy = hx.T
    
    # Compute gradients
    grad1_x = cv2.filter2D(img1, -1, hx)
    grad1_y = cv2.filter2D(img1, -1, hy)
    grad2_x = cv2.filter2D(img2, -1, hx)
    grad2_y = cv2.filter2D(img2, -1, hy)
    
    # Gradient magnitude
    mag1 = np.sqrt(grad1_x**2 + grad1_y**2)
    mag2 = np.sqrt(grad2_x**2 + grad2_y**2)
    
    # GMS (Gradient Magnitude Similarity)
    c = 170.0 # Constant from the original paper to ensure stability
    gms = (2 * mag1 * mag2 + c) / (mag1**2 + mag2**2 + c)
    
    # GMSD is the standard deviation of GMS map
    gmsd_score = np.std(gms)
    
    # To visualize structural differences, we invert the GMS map (1 = similar, 0 = different)
    # We want differences to be highlighted
    gms_diff = 1 - gms
    
    # Normalize to 0-255 for visualization
    gms_diff_normalized = cv2.normalize(gms_diff, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Apply a heatmap colormap (JET or INFERNO)
    heatmap = cv2.applyColorMap(gms_diff_normalized, cv2.COLORMAP_JET)
    
    # Convert BGR (OpenCV default) to RGB for PIL processing
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    return float(gmsd_score), heatmap_rgb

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
