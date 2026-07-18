# Visual Regression Testing PoC

This project is a fast, interactive Proof of Concept (PoC) web application for visual regression testing. It compares a baseline image against a current image using Pixelmatch, Gradient Magnitude Similarity Mean (GMSM), and Structural Similarity Index Measure (SSIM) to detect both subtle UI differences and structural regressions.

It also includes a built-in "Mock Generator" to artificially simulate realistic image differences (like color shifts, 1-pixel shifts, blur, or noise) on an image to test how the two algorithms respond.

## Core Features
* **Tier 1 - Pixelmatch**: A strict 1-to-1 pixel comparison tool that highlights exactly which pixels differ. Great for absolute exactness, but prone to failing over imperceptible anti-aliasing rendering differences across browsers.
* **Tier 2 - GMSM**: A computer vision algorithm that calculates the structural deviation between two images. It assigns a continuous score (where `0` is identical, and higher is worse), allowing visual regression tests to pass if the *structural* differences are imperceptible to the human eye.
* **Tier 3 - SSIM**: A perceptual metric that quantifies image quality degradation, modeling how the human visual system perceives changes in structural information, luminance, and contrast.
* **Interactive Results**: Features a unified pass/fail verdict system with tweakable thresholds, an interactive before/after image slider, and fullscreen lightbox zooming for inspecting sub-pixel differences.
* **Automated Test Suite**: A `pytest` powered engine ensuring the comparison algorithms remain robust. It handles test cases from code generation as well as dynamic tests dropped into folder hierarchies.
* **Test Dashboard**: A visual overview of the test suite's execution. Automatically renders SSIM, GMSM, and Pixelmatch heatmaps in-browser for any tests that fail their expected assertions.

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
cd snapshot-compare-demo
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
6. **Mock Differences**: Use the "Need to generate a mock difference?" panel at the bottom to apply artificial noise, blurs, or shifts to a single image to see how the comparison algorithms behave.

## Test Dashboard

The platform includes a test dashboard capable of executing the visual regression test suite and displaying visual feedback.

1. Navigate to the [Test Dashboard](http://localhost:8000/dashboard) using the top navigation bar.
2. Click **Run Test Suite**. This executes `pytest` via a backend endpoint and returns a structured JSON report.
3. Review the test results. Every visual regression test has an **Expected Verdict** and an **Actual Verdict**.
4. For tests that mismatch their expected behavior, you can examine the diffs via the embedded heatmaps and click them to open the full-size image in a lightbox.

### Adding Custom Test Cases

You can easily extend the test suite with your own images.
* Drop pairs of images (`*_base.png` and `*_current.png`) into the `tests/data/expected_pass/` directory to assert they should pass the algorithm threshold.
* Drop pairs of images into the `tests/data/expected_fail/` directory to assert they should fail.
* Sub-folders are supported and will automatically define the test's display name on the dashboard!
