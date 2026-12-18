# TransNetV2, for comparison

`tnet.py` reimplements TransNetV2 (Souček and Lokoč, 2020, MIT license); only its weights come from outside:
`transnetv2-pytorch-weights.pth` from the PyPI package `transnetv2-pytorch` 1.0.5 (`pip download --no-deps
transnetv2-pytorch`, then extract the .whl), loaded with `torch.load(..., weights_only=True)`.

    python3 -I eval.py transnetv2-pytorch-weights.pth video...

Writes, per video, the number of the first frame of each shot (cut probability > 0.5) and `<video>.npy` (each
frame's probability). Needs torch and ffmpeg.
