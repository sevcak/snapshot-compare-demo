# Adding Custom Test Images

You can easily add your own pairs of images to test specific edge cases without writing any code. The test suite will automatically discover them!

## Instructions

1. Copy your baseline image into the appropriate directory:
   - `expected_pass/` (if the two images should be evaluated as EQUAL)
   - `expected_fail/` (if the two images should be evaluated as DIFFERENT)

2. Name your baseline image so it ends with `_base` (e.g. `my_test_base.png`, `soccer_base.jpg`).
3. Copy your current/modified image into the **same** directory.
4. Name your modified image so it ends with `_current` (e.g. `my_test_current.png`, `soccer_current.jpg`).

That's it! Next time you run `pytest tests/test_evaluator.py`, it will automatically pair them up and run them against the engine. If they fail, the heatmaps will be generated in `tests/output/`.
