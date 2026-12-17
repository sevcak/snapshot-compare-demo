"""Render the synthetic broadcast-graphics scene used for the README showcase.

Produces three images in docs/showcase/out/:
  baseline.png     - reference render
  noise.png        - same scene, text layers shifted by 0.3 px (sub-pixel anti-aliasing change)
                     (imperceptible, should PASS)
  regression.png   - lower third nudged right, accent colour changed and the
                     temperature value updated (real regression, should FAIL)
"""
import os
import pathlib
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
URL = (HERE / "scene.html").resolve().as_uri()

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH")) if os.environ.get("CHROMIUM_PATH") else p.chromium.launch()
    page = browser.new_page(viewport={"width": 960, "height": 540})
    page.goto(URL)
    page.screenshot(path=str(OUT / "baseline.png"))

    # Sub-pixel text rendering change: what a different GPU/OS/browser produces.
    page.add_style_tag(content=".name,.title,.ticker,.temp,.bug{transform:translateX(0.3px)}")
    page.screenshot(path=str(OUT / "noise.png"))

    page.goto(URL)
    page.add_style_tag(content=":root{--accent:#e8722c} .l3{--x:66px}")
    page.evaluate("document.getElementById('t').textContent='12°'")
    page.screenshot(path=str(OUT / "regression.png"))
    browser.close()
