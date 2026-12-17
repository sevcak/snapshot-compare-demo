"""Compose docs/img/hero.png from the outputs of render_scenes.py and run_compare.py."""
import json, os, pathlib
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
OUT = HERE / "out"
IMG = HERE.parent / "img"
IMG.mkdir(exist_ok=True)
S = json.loads((OUT / "summary.json").read_text())

def chip(label, ok, value):
    cls = "pass" if ok else "fail"
    return f'<div class="chip {cls}"><span>{label}</span><b>{"PASS" if ok else "FAIL"}</b><i>{value}</i></div>'

def row(key, title, sub):
    s = S[key]
    tiles = [("Baseline", "baseline.png"), ("Current", f"{key}_aligned.png"),
             ("Pixelmatch diff", f"{key}_pixelmatch.png"), ("Hybrid diff", f"{key}_hybrid.png")]
    t = "".join(f'<figure><img src="{(OUT / f).as_uri()}"><figcaption>{c}</figcaption></figure>' for c, f in tiles)
    chips = (chip("Pixelmatch", s["pixelmatch"][1], f'{s["pixelmatch"][0]:,} px') +
             chip("GMSM", s["gmsm"][1], f'{s["gmsm"][0]:.3f}') +
             chip("SSIM", s["ssim"][1], f'{s["ssim"][0]:.3f}') +
             chip("Hybrid", s["hybrid"][1], f'{s["hybrid"][0]:,} flat px'))
    v = "pass" if s["combined"] else "fail"
    return f'''<section><header><h2>{title}</h2><p>{sub}</p></header>
      <div class="grid">{t}<div class="side">{chips}<div class="verdict {v}">{"PASS" if s["combined"] else "FAIL"}</div></div></div></section>'''

html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#0f172a;font-family:"Outfit","Inter","DejaVu Sans",sans-serif;color:#e2e8f0;width:1720px}}
.wrap{{padding:30px 36px 8px}}
section{{background:#1e293b;border:1px solid #334155;border-radius:14px;padding:18px 22px 20px;margin-bottom:22px}}
header{{display:flex;align-items:baseline;gap:16px;margin-bottom:12px}}
h2{{margin:0;font-size:24px;color:#f8fafc}} header p{{margin:0;color:#94a3b8;font-size:17px}}
.grid{{display:flex;gap:14px;align-items:flex-start}}
figure{{margin:0;width:320px}} figure img{{width:320px;height:180px;display:block;border-radius:6px;border:1px solid #334155;object-fit:cover}}
figcaption{{font-size:15px;color:#cbd5e1;margin-top:7px;text-align:center}}
.side{{flex:1;display:flex;flex-direction:column;gap:6px;margin-left:6px}}
.chip{{display:grid;grid-template-columns:84px 48px 1fr;white-space:nowrap;align-items:center;font-size:14px;padding:5px 10px;border-radius:6px;background:#0f172a}}
.chip span{{color:#cbd5e1}} .chip i{{font-style:normal;color:#94a3b8;text-align:right}}
.pass b{{color:#4ade80}} .fail b{{color:#f87171}}
.verdict{{margin-top:6px;text-align:center;font-weight:800;font-size:26px;letter-spacing:2px;padding:6px;border-radius:8px}}
.verdict.pass{{color:#4ade80;background:rgba(74,222,128,.12);border:1px solid #166534}}
.verdict.fail{{color:#f87171;background:rgba(248,113,113,.12);border:1px solid #7f1d1d}}
</style></head><body><div class="wrap">
{row("noise", "Rendering noise", "text layers shifted by 0.3 px: Pixelmatch flags thousands of pixels, the pipeline sees only anti-aliased edges")}
{row("regression", "Real regression", "lower third nudged 6 px, accent colour changed, temperature value changed")}
</div></body></html>'''
(OUT / "hero.html").write_text(html)

with sync_playwright() as p:
    exe = os.environ.get("CHROMIUM_PATH")
    browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
    page = browser.new_page(viewport={"width": 1720, "height": 600}, device_scale_factor=1)
    page.goto((OUT / "hero.html").as_uri())
    page.wait_for_timeout(300)
    page.screenshot(path=str(IMG / "hero.png"), full_page=True)
    browser.close()
