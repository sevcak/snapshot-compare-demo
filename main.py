import json
import os
import subprocess

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from processing.comparator import compare_images
from processing.mock import apply_mock_difference

app = FastAPI(title="Visual Regression Testing PoC")

app.mount("/static", StaticFiles(directory="static"), name="static")

os.makedirs("tests/output", exist_ok=True)
app.mount("/test-artifacts", StaticFiles(directory="tests/output"), name="test-artifacts")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/dashboard", response_class=HTMLResponse)
async def get_dashboard():
    with open("templates/dashboard.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/compare")
async def compare_endpoint(
    baseline: UploadFile = File(...), 
    current: UploadFile = File(...),
    pm_threshold: float = Form(0.1),
    pm_allowed: int = Form(0),
    gmsm_threshold: float = Form(0.05),
    ssim_threshold: float = Form(0.95),
    smoothing_radius: int = Form(11),
    patch_size: int = Form(32),
    early_exit: bool = Form(False)
):
    baseline_bytes = await baseline.read()
    current_bytes = await current.read()
    
    # Process images and get results
    results = compare_images(
        baseline_bytes, 
        current_bytes, 
        pm_threshold=pm_threshold, 
        pm_allowed=pm_allowed, 
        gmsm_threshold=gmsm_threshold,
        ssim_threshold=ssim_threshold,
        smoothing_radius=smoothing_radius,
        patch_size=patch_size,
        early_exit=early_exit
    )
    
    return results

@app.post("/api/generate-mock")
async def generate_mock_endpoint(image: UploadFile = File(...), mock_type: str = Form(...)):
    image_bytes = await image.read()
    
    # Generate mock image bytes
    mocked_bytes = apply_mock_difference(image_bytes, mock_type)
    
    # Return as raw bytes (PNG)
    return Response(content=mocked_bytes, media_type="image/png")

@app.get("/api/tests/run")
async def run_tests(early_exit: bool = False):
    report_path = "tests/output/report.json"
    
    # Run pytest using the venv executable
    pytest_exe = os.path.join("venv", "bin", "pytest")
    if not os.path.exists(pytest_exe):
        pytest_exe = "pytest" # fallback
        
    env = os.environ.copy()
    env["VRT_EARLY_EXIT"] = "1" if early_exit else "0"
        
    subprocess.run([pytest_exe, "tests/test_evaluator.py", "--json-report", f"--json-report-file={report_path}"], env=env)
    
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"error": "Test report not generated"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
