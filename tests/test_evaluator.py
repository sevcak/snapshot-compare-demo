import os
import cv2
import numpy as np
import base64
import pytest
from PIL import Image
import io
import glob

# Import the comparator module we want to test
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from processing import comparator
import dataclasses

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

def setup_module(module):
    """Ensure the output directory exists before running tests."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_base_image():
    """Generates a base image with some shapes and text to mimic real content."""
    img = np.ones((512, 512, 3), dtype=np.uint8) * 255
    # Add a background pattern
    for i in range(0, 512, 50):
        cv2.line(img, (i, 0), (i, 512), (200, 200, 200), 1)
        cv2.line(img, (0, i), (512, i), (200, 200, 200), 1)
    
    # Add some text (high frequency edges)
    cv2.putText(img, "TESTING ENGINE", (50, 256), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    
    # Add a solid shape
    cv2.rectangle(img, (100, 100), (200, 200), (0, 150, 0), -1)
    
    return img

def image_to_bytes(img_np):
    """Converts a numpy image (BGR or RGB) to PNG bytes."""
    # Convert BGR (opencv default) to RGB for PIL
    img_rgb = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()

def save_base64_to_disk(b64_str, filename):
    """Helper to save a base64 image string to disk for manual review."""
    header_end = b64_str.find(',')
    if header_end != -1:
        b64_str = b64_str[header_end + 1:]
    
    img_data = base64.b64decode(b64_str)
    with open(os.path.join(OUTPUT_DIR, filename), "wb") as f:
        f.write(img_data)

def assert_verdict(baseline_np, current_np, expected_pass: bool, test_name: str, smoothing_radius=11, ssim_threshold=0.92, patch_size=32, record_property=None):
    """
    Runs compare_images. If the overall combined verdict does not match expected_pass,
    saves the resulting diff images to disk and raises an AssertionError.
    """
    baseline_bytes = image_to_bytes(baseline_np)
    current_bytes = image_to_bytes(current_np)
    
    early_exit = os.environ.get("VRT_EARLY_EXIT", "0") == "1"
    
    # Run the comparison
    results = comparator.compare_images(
        baseline_bytes, 
        current_bytes, 
        pm_threshold=0.1, 
        pm_allowed=0, 
        gmsm_threshold=0.06, 
        ssim_threshold=ssim_threshold, 
        smoothing_radius=smoothing_radius,
        patch_size=patch_size,
        early_exit=early_exit
    )
    results = dataclasses.asdict(results)
    
    if record_property:
        skipped = []
        if results.get("gmsm") is None: skipped.append("gmsm")
        if results.get("ssim") is None: skipped.append("ssim")
        if results.get("hybrid") is None: skipped.append("hybrid")
        if skipped:
            record_property("skipped_phases", skipped)
        
    actual_pass = results["verdicts"]["combined"]
    
    # Always save baseline and current images to display on the dashboard
    save_base64_to_disk(results["baseline_image"], f"{test_name}_baseline.png")
    save_base64_to_disk(results["current_image"], f"{test_name}_current.png")
    
    if actual_pass != expected_pass:
        # Save artifacts for the AI to debug
        if results.get("pixelmatch"):
            save_base64_to_disk(results["pixelmatch"]["diff_image"], f"{test_name}_pixelmatch.png")
        if results.get("gmsm"):
            save_base64_to_disk(results["gmsm"]["diff_image"], f"{test_name}_gmsm.png")
        if results.get("ssim"):
            save_base64_to_disk(results["ssim"]["diff_image"], f"{test_name}_ssim.png")
        if results.get("hybrid"):
            save_base64_to_disk(results["hybrid"]["diff_image"], f"{test_name}_hybrid.png")
        
        print(f"\n--- {test_name} SCORES ---")
        if results.get("pixelmatch"):
            print(f"Pixelmatch: {results['pixelmatch']['score']} (Passed: {results['pixelmatch']['passed']})")
        if results.get("gmsm"):
            print(f"GMSM: {results['gmsm']['score']} (Passed: {results['gmsm']['passed']})")
        if results.get("ssim"):
            print(f"SSIM: {results['ssim']['score']} (Passed: {results['ssim']['passed']})")
        if results.get("hybrid"):
            print(f"Hybrid: flat_diff_pixels={results['hybrid']['flat_diff_pixels']} (Passed: {results['hybrid']['passed']})")
        
        assert actual_pass == expected_pass, (
            f"Test '{test_name}' failed! Expected combined pass={expected_pass}, got {actual_pass}. "
            f"Artifacts saved to {OUTPUT_DIR}."
        )

# --- Test Cases ---

def test_identical_images(record_property):
    record_property("expected", "PASS")
    base = generate_base_image()
    assert_verdict(base, base, expected_pass=True, test_name="identical_images", record_property=record_property)

def test_localized_change(record_property):
    """A localized drawing must fail the test."""
    record_property("expected", "FAIL")
    base = generate_base_image()
    current = base.copy()
    # Draw a blue circle
    cv2.circle(current, (300, 300), 20, (255, 0, 0), -1)
    
    assert_verdict(base, current, expected_pass=False, test_name="localized_change", record_property=record_property)

def test_subpixel_shift_with_smoothing(record_property):
    """A 1-pixel shift should PASS when smoothing is enabled."""
    record_property("expected", "PASS")
    base = generate_base_image()
    current = np.roll(base, 1, axis=0) # Shift down by 1 pixel
    
    assert_verdict(base, current, expected_pass=True, test_name="subpixel_shift_with_smoothing", smoothing_radius=21, record_property=record_property)

def test_shift_handled_by_alignment(record_property):
    """A 1-pixel shift should PASS even without smoothing, because alignment fixes it."""
    record_property("expected", "PASS")
    base = generate_base_image()
    current = np.roll(base, 1, axis=0)
    
    assert_verdict(base, current, expected_pass=True, test_name="shift_handled_by_alignment", smoothing_radius=0, record_property=record_property)

def test_compression_noise(record_property):
    """Subtle global noise should PASS when smoothing is enabled."""
    record_property("expected", "PASS")
    base = generate_base_image()
    
    # Add subtle gaussian noise
    noise = np.random.normal(0, 5, base.shape)
    current = np.clip(base + noise, 0, 255).astype(np.uint8)
    
    assert_verdict(base, current, expected_pass=True, test_name="compression_noise", smoothing_radius=11, record_property=record_property)


# --- User Provided Test Cases ---

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

def get_user_test_cases():
    cases = []
    # Find expected pass
    pass_dir = os.path.join(DATA_DIR, "expected_pass")
    if os.path.exists(pass_dir):
        for base_file in glob.glob(os.path.join(pass_dir, "**", "*_base.*"), recursive=True):
            current_file = base_file.replace("_base.", "_current.")
            if os.path.exists(current_file):
                name = os.path.basename(base_file).split("_base.")[0]
                cases.append((base_file, current_file, True, f"user_pass_{name}"))

    # Find expected fail
    fail_dir = os.path.join(DATA_DIR, "expected_fail")
    if os.path.exists(fail_dir):
        for base_file in glob.glob(os.path.join(fail_dir, "**", "*_base.*"), recursive=True):
            current_file = base_file.replace("_base.", "_current.")
            if os.path.exists(current_file):
                name = os.path.basename(base_file).split("_base.")[0]
                cases.append((base_file, current_file, False, f"user_fail_{name}"))
    
    return cases

@pytest.mark.parametrize("base_path, current_path, expected_pass, test_name", get_user_test_cases())
def test_user_provided_images(base_path, current_path, expected_pass, test_name, record_property):
    record_property("expected", "PASS" if expected_pass else "FAIL")
    base_np = cv2.imread(base_path)
    current_np = cv2.imread(current_path)
    
    assert base_np is not None, f"Could not read {base_path}"
    assert current_np is not None, f"Could not read {current_path}"
    
    assert_verdict(base_np, current_np, expected_pass=expected_pass, test_name=test_name, smoothing_radius=11, record_property=record_property)
