# Visual Regression Testing PoC

This project is a fast, interactive Proof of Concept (PoC) web application for visual regression testing. It compares a baseline image against a current image using Pixelmatch, Gradient Magnitude Similarity Mean (GMSM), and Structural Similarity Index Measure (SSIM) to detect both subtle UI differences and structural regressions.

It also includes a built-in "Mock Generator" to artificially simulate realistic image differences (like color shifts, 1-pixel shifts, blur, or noise) on an image to test how the two algorithms respond.

## Core Features
* **Tier 1 - Pixelmatch**: A strict 1-to-1 pixel comparison tool that highlights exactly which pixels differ. Great for absolute exactness, but prone to failing over imperceptible anti-aliasing rendering differences across browsers.
* **Tier 2 - GMSM**: A computer vision algorithm that calculates the structural deviation between two images. It assigns a continuous score (where `0` is identical, and higher is worse), allowing visual regression tests to pass if the *structural* differences are imperceptible to the human eye.
* **Tier 3 - SSIM**: A perceptual metric that quantifies image quality degradation, modeling how the human visual system perceives changes in structural information, luminance, and contrast.
* **Interactive Results**: Features a unified pass/fail verdict system with tweakable thresholds, an interactive before/after image slider, and fullscreen lightbox zooming for inspecting sub-pixel differences.

## Prerequisites

To run this project, you will need the following installed on your machine:
* **Python 3.8+**
* **Git** (for cloning the repository)

## Setup & Installation

Follow these steps to reproduce the environment and launch the application locally.

### 1. Clone the repository
First, clone the repository to your local machine and navigate into the project folder:
```bash
git clone <repository-url>
cd gmsd_demo
```
*(Replace `<repository-url>` with the actual URL of this repository).*

### 2. Set up a virtual environment
It is highly recommended to run this project inside an isolated Python virtual environment to avoid dependency conflicts.
```bash
# Create the virtual environment
python -m venv venv

# Activate the virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 3. Install dependencies
With the virtual environment activated, install the required Python packages using `pip`:
```bash
pip install -r requirements.txt
```
*Note: This will install `fastapi`, `uvicorn`, `pixelmatch`, `opencv-python-headless`, `scikit-image` (For SSIM computation), `numpy`, and `Pillow`.*

### 4. Run the application
Start the FastAPI backend server using Uvicorn:
```bash
uvicorn main:app --reload
```

### 5. Access the Web App
Once the server is running, open your favorite web browser and navigate to:
[http://localhost:8000](http://localhost:8000)

## Usage
1. **Upload Images**: Drag and drop a Baseline image and a Current image into the designated drop zones.
2. **Tweak Parameters**: Adjust the Pixelmatch and GMSD thresholds as needed for your tolerance levels.
3. **Compare**: Click "Run Comparison". The dashboard will slide into view, revealing the overall pass/fail verdicts, an interactive before/after slider, and the individual heatmap visual diffs for both algorithms. Click on any image or slider to inspect it in fullscreen mode!
4. **Mock Differences**: Use the "Need to generate a mock difference?" panel at the bottom to apply artificial noise, blurs, or shifts to a single image to see how the comparison algorithms behave.
