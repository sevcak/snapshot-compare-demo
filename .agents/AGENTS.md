# Project Rules: Visual Regression Testing PoC

This project is an advanced, automated visual regression testing platform. It serves both as an interactive evaluator dashboard and as an automated CI/CD test runner. Future agents interacting with this repository MUST adhere strictly to the following guidelines:

## 1. Tech Stack & Architecture
- **Backend**: Python 3.8+ using `FastAPI` and `uvicorn`. Do NOT use Django or Flask.
- **Frontend**: Pure HTML, CSS, and Vanilla JavaScript.
- **Frameworks**: Do NOT introduce modern JS frameworks (React, Vue, Angular, Svelte) or CSS frameworks (Tailwind, Bootstrap). The project is built completely natively.
- **Core Engine Stack**: 
  - `cv2` (OpenCV-python-headless)
  - `numpy`
  - `skimage` (scikit-image) for structural similarity.
  - A python port of `pixelmatch`.

## 2. Design Aesthetics (STRICT)
- The project follows a highly polished **Glassmorphism** and Dark Mode aesthetic.
- You must use the curated CSS variables defined at the top of `/static/css/style.css` (e.g., `--bg-color`, `--glass-bg`, `--accent-blue`).
- Never use generic or flat colors (`red`, `blue`, `#000000`).
- Any new panels or sections MUST utilize the `.glass-panel` utility class to maintain the `backdrop-filter: blur(16px)` design consistency.
- Any new buttons MUST use the `.primary-btn` or `.secondary-btn` utility classes.

## 3. Automated Testing Rules
- Visual regression tests run via `pytest` and `pytest-json-report`. Do not use `unittest`.
- Do NOT modify the baseline or current images stored in `tests/data/` unless explicitly instructed by the user.
- New test cases should be added dynamically by dropping `*_base.png` and `*_current.png` pairs into the `tests/data/expected_pass/` or `tests/data/expected_fail/` directories. Sub-folders are supported.
- **Debugging Test Failures**: When a test fails its expected assertion, always navigate to the `tests/output/` directory and use your `view_file` tool to visually inspect the generated heatmap artifacts (`_ssim.png`, `_gmsm.png`, `_pixelmatch.png`, `_baseline.png`, `_current.png`). These artifacts contain the exact reason why the computer vision algorithm failed the test.
