"""Run the comparison pipeline on the showcase pairs and dump scores + diff images."""
import base64, io, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from processing.comparator import compare_images

OUT = pathlib.Path(__file__).parent / "out"

def save(data_url, path):
    path.write_bytes(base64.b64decode(data_url.split(",", 1)[1]))

summary = {}
for name in ("noise", "regression"):
    r = compare_images((OUT / "baseline.png").read_bytes(), (OUT / f"{name}.png").read_bytes())
    save(r.current_image, OUT / f"{name}_aligned.png")
    for m in ("pixelmatch", "gmsm", "ssim", "hybrid"):
        save(getattr(r, m).diff_image, OUT / f"{name}_{m}.png")
    summary[name] = {
        "pixelmatch": [r.pixelmatch.score, r.pixelmatch.passed],
        "gmsm": [round(r.gmsm.score, 4), r.gmsm.passed],
        "ssim": [round(r.ssim.score, 4), r.ssim.passed],
        "hybrid": [r.hybrid.flat_diff_pixels, r.hybrid.passed],
        "combined": r.verdicts.combined,
    }
print(json.dumps(summary, indent=1))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
