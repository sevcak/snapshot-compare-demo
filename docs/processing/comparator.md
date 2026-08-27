# Snapshot Comparator

The snapshot comparator is a utility for comparing two images (a *baseline* and a *current* image) to determine whether they are visually equivalent. It is mainly used for visual regression testing of rendered UI (screenshots, canvases, exported graphics), but it works on any pair of images.

Unlike a plain pixel diff, the comparator combines several comparison metrics into a single pipeline so that imperceptible rendering noise (anti-aliasing, sub-pixel shifts, compression artifacts) doesn't cause false failures, while still catching real visual regressions.

The comparator is implemented as a set of plain Python functions (no test-framework dependency), so it can be wrapped into any test fixture, CLI, or CI step.

## Table of Contents
- [Comparison Pipeline](#comparison-pipeline)
- [Basic usage](#basic-usage)
- [Parameters](#parameters)
- [Understanding the result](#understanding-the-result)
- [Image preprocessing](#image-preprocessing)

## Comparison Pipeline

Visual regression tests often suffer from flakiness caused by imperceptible sub-pixel rendering differences, font anti-aliasing variations, and compression artifacts. To avoid this, the comparator runs images through a multi-tiered pipeline, moving from strict pixel-matching to more tolerant structural/perceptual metrics.

1. **Pixelmatch** - A strict, per-pixel color comparison. Fast, and a good absolute-exactness check, but prone to failing on imperceptible anti-aliasing differences across browsers/OSes. If this stage passes, the images are considered identical and the pipeline can stop here.
2. **GMSM (Gradient Magnitude Similarity Mean)** - A structural-deviation score computed from image gradients. Lets a comparison pass when *structural* differences are imperceptible, even if many pixels technically differ due to sub-pixel shifts or minor layout nudges.
3. **SSIM (Structural Similarity Index Measure)** - A perceptual metric modeling how the human visual system perceives changes in structure, luminance, and contrast. Acts as a second structural check.
4. **Hybrid metric** - A gradient-masked version of the Pixelmatch diff. It filters out differing pixels that sit on high-frequency edges (where anti-aliasing usually happens), isolating genuine, non-edge color/layout shifts.

> **Note: Early exit:** Passing `early_exit=True` short-circuits the pipeline as soon as a stage's outcome already determines the final verdict (Pixelmatch passes, or GMSM/SSIM fails). This skips the remaining, more expensive stages. Fields for skipped stages are left as `None` in the result.

The final (`combined`) verdict is a **pass** only if GMSM, SSIM, and the Hybrid metric all pass, or if Pixelmatch alone passes and the pipeline exited early.

## Basic usage

The comparator's entry point is `compare_images`, which takes the raw bytes of two images and returns a structured result:

```python
from processing.comparator import compare_images

with open("baseline.png", "rb") as f:
    baseline_bytes = f.read()
with open("current.png", "rb") as f:
    current_bytes = f.read()

result = compare_images(baseline_bytes, current_bytes)

if not result.verdicts.combined:
    raise AssertionError("Images do not match")
```

Both images must be readable by [Pillow](https://pillow.readthedocs.io/) (PNG, JPEG, etc.). If the two images differ in size, the current image is resized to match the baseline before comparison.

## Parameters

```python
compare_images(
    baseline_bytes,
    current_bytes,
    pm_threshold=0.1,
    pm_allowed=0,
    gmsm_threshold=0.05,
    ssim_threshold=0.95,
    smoothing_radius=11,
    patch_size=32,
    early_exit=False,
)
```

### Required parameters

- `baseline_bytes` (`bytes`): Raw bytes of the baseline/expected image.
- `current_bytes` (`bytes`): Raw bytes of the current/actual image.

### Optional parameters

- `pm_threshold` (`float`, default `0.1`): Pixelmatch's per-pixel color matching threshold, `0` to `1`. Lower values are more sensitive to color differences; `0` requires an exact match, `1` allows any color difference.
- `pm_allowed` (`int`, default `0`): Maximum number of differing pixels (as counted by Pixelmatch) that are still considered a pass.
- `gmsm_threshold` (`float`, default `0.05`): Maximum allowed GMSM worst-patch deviation, `0` to `1`. Lower is stricter.
- `ssim_threshold` (`float`, default `0.95`): Minimum required SSIM worst-patch score, `0` to `1`. Higher is stricter.
- `smoothing_radius` (`int`, default `11`): Gaussian blur radius, in pixels, applied before the GMSM/SSIM stages to reduce sensitivity to sub-pixel rendering noise. Automatically rounded up to the next odd number. Set to `0` to disable blurring.
- `patch_size` (`int`, default `32`): Side length, in pixels, of the square blocks used to compute the "worst patch" GMSM/SSIM score, instead of a single global average. Smaller patches are more sensitive to small, localized regressions.
- `early_exit` (`bool`, default `False`): Skip remaining pipeline stages once the verdict is already determined (see [Comparison Pipeline](#comparison-pipeline)).

> **Recommendation:** Keep `pm_threshold`, `gmsm_threshold`, and the tolerance implied by `ssim_threshold` as small/strict as practical. Overly permissive thresholds (e.g. `pm_threshold` near or above `0.5`, or `ssim_threshold` far below `0.95`) can hide real, meaningful visual regressions. Start strict and loosen only the specific parameter causing false failures for a given test.

## Understanding the result

`compare_images` returns a `ComparisonResult`:

| Field | Type | Description |
|---|---|---|
| `baseline_image` | `str` | Base64 PNG data URI of the baseline image, after alignment and cropping (see [Image preprocessing](#image-preprocessing)). |
| `current_image` | `str` | Base64 PNG data URI of the current image, after alignment and cropping. |
| `pixelmatch` | `MetricResult` | Pixelmatch stage result. Always populated. |
| `gmsm` | `MetricResult` or `None` | GMSM stage result. `None` if skipped via `early_exit`. |
| `ssim` | `MetricResult` or `None` | SSIM stage result. `None` if skipped via `early_exit`. |
| `hybrid` | `MetricResult` or `None` | Hybrid metric result. `None` if skipped via `early_exit`. |
| `verdicts` | `Verdicts` | Pass/fail outcome per stage, plus the final `combined` verdict. |

Each `MetricResult` contains:

| Field | Type | Description |
|---|---|---|
| `score` | `float` or `None` | Differing pixel count (Pixelmatch), worst-patch deviation (GMSM), or worst-patch similarity (SSIM). Not used by the Hybrid metric. |
| `diff_image` | `str` | Base64 PNG data URI of the diff image or heatmap for this metric. |
| `passed` | `bool` | Whether this stage's score satisfied its configured threshold. |
| `flat_diff_pixels` | `int` or `None` | Only set on the Hybrid result: number of Pixelmatch-flagged pixels classified as flat color shifts rather than anti-aliased edges. |

`Verdicts` contains a boolean (or `None`, if the stage was skipped) per stage — `pixelmatch_only`, `gmsm_only`, `ssim_only`, `hybrid_only` — plus `combined`, the overall pass/fail result to act on.

## Image preprocessing

Before any metric is computed, both images go through the same preprocessing steps, and the resulting (not the original) images are what's returned as `baseline_image`/`current_image`:

1. **Resize** — if the two images differ in size, the current image is resized to match the baseline.
2. **Alignment** — the current image is shifted (up to a few pixels) to best align with the baseline, to compensate for minor rendering/capture offsets that aren't real regressions.
3. **Content cropping** — both images are cropped to the union bounding box of their non-empty (non-white, non-transparent) content, so unrelated surrounding whitespace doesn't affect the comparison.