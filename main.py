from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
import uvicorn
from processing import compare_images, apply_mock_difference
import base64

app = FastAPI(title="Visual Regression Testing PoC")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/compare")
async def compare_endpoint(
    baseline: UploadFile = File(...), 
    current: UploadFile = File(...),
    pm_threshold: float = Form(0.1),
    pm_allowed: int = Form(0),
    gmsm_threshold: float = Form(0.05),
    ssim_threshold: float = Form(0.95),
    smoothing_radius: int = Form(11)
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
        smoothing_radius=smoothing_radius
    )
    
    return results

@app.post("/api/generate-mock")
async def generate_mock_endpoint(image: UploadFile = File(...), mock_type: str = Form(...)):
    image_bytes = await image.read()
    
    # Generate mock image bytes
    mocked_bytes = apply_mock_difference(image_bytes, mock_type)
    
    # Return as raw bytes (PNG)
    return Response(content=mocked_bytes, media_type="image/png")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
