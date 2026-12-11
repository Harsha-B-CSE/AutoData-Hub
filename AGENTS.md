# Project Rules
- Always use `.\.venv-gpu\Scripts\python.exe` on Windows PowerShell (use `;` instead of `&&`).
- Never modify `modules/voice/audio_metrics.py`.
- Never reintroduce `deepfilternet`, `mp_senet`, or STFT spectral gating fallbacks.
- Keep all changes minimal and run `.\.venv-gpu\Scripts\python.exe verify_codebase.py` before finishing.
