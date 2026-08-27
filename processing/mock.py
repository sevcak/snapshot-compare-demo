import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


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
