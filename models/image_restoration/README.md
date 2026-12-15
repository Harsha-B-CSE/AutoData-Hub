# Image Restoration Model Weights

Large neural network weights (`*.onnx`, `*.pt`, `*.data`) are **not tracked in git** — they are gitignored so multi-hundred-megabyte binaries are never committed accidentally. This README keeps the directory structure tracked.

Download the checksum-verified weights (identical files work for both CPU and GPU installs) with:

```powershell
python -m utils.setup_vision_models --all
```

Until weights are downloaded, image restoration transparently falls back to the Tier-1 OpenCV classical pipeline, which works immediately with no downloads.
