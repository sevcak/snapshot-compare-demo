"""Screenshot the running web UI (uvicorn main:app --port 8765) after comparing the regression pair."""
import os, pathlib
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
OUT = HERE / "out"
BASE = os.environ.get("APP_URL", "http://localhost:8765")

with sync_playwright() as p:
    exe = os.environ.get("CHROMIUM_PATH")
    browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    page.goto(BASE)
    page.set_input_files("#baseline", str(OUT / "baseline.png"))
    page.set_input_files("#current", str(OUT / "regression.png"))
    page.click("#compareBtn")
    page.wait_for_selector("#results-dashboard:not(.hidden)")
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / "ui_full.png"), full_page=True)
    page.locator("#results-dashboard").screenshot(path=str(OUT / "ui_results.png"))
    browser.close()

# Before/after slider animation for the README GIF.
with sync_playwright() as p:
    exe = os.environ.get("CHROMIUM_PATH")
    browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
    page = browser.new_page(viewport={"width": 1100, "height": 1400})
    page.goto(BASE)
    page.set_input_files("#baseline", str(OUT / "baseline.png"))
    page.set_input_files("#current", str(OUT / "regression.png"))
    page.click("#compareBtn")
    page.wait_for_selector("#results-dashboard:not(.hidden)")
    page.wait_for_timeout(1000)
    slider = page.locator("#original-slider")
    slider.scroll_into_view_if_needed()
    page.evaluate("document.getElementById('original-slider').scrollIntoView({block: 'center'})")
    page.wait_for_timeout(500)
    box = slider.bounding_box()
    # The image is letterboxed (object-fit: contain) inside the slider; find the drawn area.
    nat = page.evaluate("(() => { const i = document.getElementById('res-baseline'); return [i.naturalWidth, i.naturalHeight]; })()")
    draw_w = box["height"] * nat[0] / nat[1]
    left = box["x"] + (box["width"] - draw_w) / 2
    y = box["y"] + box["height"] / 2
    x0, x1 = left + draw_w * 0.08, left + draw_w * 0.92
    clip = {"x": left, "y": box["y"], "width": draw_w, "height": box["height"]}
    frames = []
    import math
    n = 40
    page.mouse.move(box["x"] + box["width"] / 2, y)
    page.mouse.down()
    for i in range(n):
        x = (x0 + x1) / 2 + (x1 - x0) / 2 * math.sin(2 * math.pi * i / n)
        page.mouse.move(x, y)
        frames.append(page.screenshot(clip=clip))  # centre -> right -> left -> centre
    page.mouse.up()
    browser.close()

from PIL import Image
import io
ims = [Image.open(io.BytesIO(f)).convert("RGB") for f in frames]
w = 640
ims = [im.resize((w, round(im.height * w / im.width)), Image.LANCZOS) for im in ims]
# One shared palette for all frames, so colours don't flicker between frames.
sheet = Image.new("RGB", (w, ims[0].height * 3))
for k, i in enumerate((0, len(ims) // 4, 3 * len(ims) // 4)):
    sheet.paste(ims[i], (0, k * ims[0].height))
palette = sheet.quantize(colors=255, method=Image.Quantize.FASTOCTREE)
pal = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in ims]
pal[0].save(OUT / "slider.gif", save_all=True, append_images=pal[1:], duration=70, loop=0, optimize=True)

# Publish to docs/img: the GIF, and the results view cropped to verdict, slider and diff cards.
import shutil
IMG = HERE.parent / "img"
IMG.mkdir(exist_ok=True)
shutil.copy(OUT / "slider.gif", IMG / "slider.gif")
res = Image.open(OUT / "ui_results.png")
res.crop((0, 0, res.width, min(res.height, 1500))).save(IMG / "ui-results.png", optimize=True)
