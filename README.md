# Visual Regression Testing PoC

This project is a fast, interactive Proof of Concept (PoC) web application for visual regression testing. It compares a baseline image against a current image using Pixelmatch, Gradient Magnitude Similarity Mean (GMSM), and Structural Similarity Index Measure (SSIM) to detect both subtle UI differences and structural regressions.

It also includes a built-in "Mock Generator" to artificially simulate realistic image differences (like color shifts, 1-pixel shifts, blur, or noise) on an image to test how the two algorithms respond.

## The Evaluation Pipeline

Visual regression testing tools often suffer from flakiness due to imperceptible sub-pixel rendering differences, font anti-aliasing variations, and browser compression artifacts. To combat this, our Evaluator runs images through a multi-tiered pipeline, moving from strict pixel-matching to advanced structural and perceptual metrics.

### 1. Pixelmatch
A strict 1-to-1 pixel comparison tool that highlights exactly which pixels differ. 
* **Pros**: Great for absolute exactness. Extremely fast.
* **Cons**: Prone to failing over imperceptible anti-aliasing rendering differences across browsers or operating systems.
* *Pipeline Logic*: If this passes, the images are essentially identical, and the pipeline can exit early with a **PASS**. If it fails, the pipeline continues to structural checks.

### 2. GMSM (Gradient Magnitude Similarity Mean)
A computer vision algorithm that calculates the structural deviation between two images. It assigns a continuous score (where `0` is identical, and higher is worse).
* **Purpose**: Allows visual regression tests to pass if the *structural* differences are imperceptible to the human eye, even if thousands of pixels technically differ due to sub-pixel shifts or layout nudges.

### 3. SSIM (Structural Similarity Index Measure)
A perceptual metric that quantifies image quality degradation, modeling how the human visual system perceives changes in structural information, luminance, and contrast.
* **Purpose**: Acts as a secondary structural check to ensure the overall integrity of the layout remains perceptually the same.

### 4. Hybrid Metric
A gradient-masked approach to Pixelmatch. 
* **Purpose**: It filters out pixel differences that occur along high-frequency edges (where sub-pixel rendering and anti-aliasing usually happen) to isolate real, substantive color shifts and layout differences. 
* *Final Verdict*: If the structural checks (GMSM & SSIM) pass, and the Hybrid metric proves there are no major non-edge pixel shifts, the test results in a definitive **PASS**.

### Early Exit Strategy
A performance optimization toggle that short-circuits the evaluation pipeline. If a definitive PASS/FAIL verdict is reached early on in the pipeline, subsequent resource-intensive computer vision algorithms are skipped.

## Core Features
* **Interactive Results & Pipeline UX**: Features a unified pass/fail verdict system with tweakable thresholds. The UI clearly visualizes the evaluation pipeline progression (`Pixelmatch ➔ GMSM ➔ SSIM ➔ Hybrid`) and includes an interactive before/after image slider with fullscreen lightbox zooming.
* **Automated Test Suite**: A `pytest` powered engine ensuring the comparison algorithms remain robust. It handles test cases from code generation as well as dynamic tests dropped into folder hierarchies.
* **Test Dashboard**: A visual overview of the test suite's execution. Automatically renders SSIM, GMSM, Hybrid, and Pixelmatch heatmaps in-browser for any tests that fail their expected assertions. Handles tests that were skipped due to Early Exit cleanly.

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
2. **Tweak Parameters**: Adjust the algorithmic thresholds or enable the "Early Exit" toggle to skip unnecessary evaluation phases.
3. **Compare**: Click "Run Comparison". The dashboard will slide into view, revealing the pipeline progression, a clear final verdict, and the individual heatmap visual diffs for all executed algorithms. Click on any image or slider to inspect it in fullscreen mode!
4. **Mock Differences**: Use the "Need to generate a mock difference?" panel at the bottom to apply artificial noise, blurs, or shifts to a single image to see how the comparison algorithms behave.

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
