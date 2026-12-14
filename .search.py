import os
import subprocess

for term in ["PipelineManifest", "compute_adaptive_crf", "selected_crf", "MotionCompensatedTemporalFilter", "temporal_consistency_gain"]:
    out = subprocess.run(["python", "-c", "import sys; print(sys.executable)"], capture_output=True, text=True)
    files = []
    for root, dirs, names in os.walk("."):
        if "__pycache__" in root:
            continue
        for n in names:
            if n.endswith(".py"):
                p = os.path.join(root, n)
                try:
                    with open(p, encoding="utf-8", errors="ignore") as f:
                        if term in f.read():
                            files.append(p)
                except Exception:
                    pass
    print(term, "->", files)
