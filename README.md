# AutoData-Hub

[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.66.1-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2013-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**AutoData-Hub** is a local-first, privacy-preserving multi-modal MLOps preprocessing and enhancement platform spanning **Tabular Datasets**, **Image Datasets**, **Voice / Audio**, and **Video Media**. Streamlit provides the interactive workbench for all four modalities. The React dashboard and automated clients use FastAPI for tabular and image jobs.

> **Security & Runtime Boundary:** AutoData-Hub is designed for local single-host evaluation and controlled development workflows. Bind services to loopback (`127.0.0.1`) unless fronted by an authenticated reverse proxy.

---

## 1. System Architecture Diagram

```text
+-----------------------------------------------------------------------------------+
|                        MULTIMODAL INGESTION & ROUTER (app.py)                     |
|   Tabular (.csv/.parquet/.xlsx/.json/SQL)  |  Image (.png/.jpg/.webp/.zip)        |
|   Voice (.wav/.mp3/.flac/.ogg/.m4a/mic)    |  Video (.mp4/.avi/.mov/.mkv/.webm)   |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|               SINGLETON HARDWARE ENGINE (modules/image/gpu_manager.py)            |
|   Process-local LRU -> get_cached_hardware_context()                              |
|   - Queries torch.cuda.is_available() & onnxruntime.get_available_providers()     |
|   - GPU-first providers; skips ORT DLL preload when torch already mapped CUDA     |
|   - Bounds CPU threads: max(1, min(os.cpu_count() - 1, 4))                        |
+------+------------------------+-------------------------+-------------------------+
       |                        |                         |                         |
       v                        v                         v                         v
+--------------+      +------------------+      +------------------+      +------------------+
| TABULAR CORE |      |   VISION CORE    |      |    VOICE CORE    |      |    VIDEO CORE    |
| modules/     |      | modules/image/   |      | modules/voice/   |      | modules/video/   |
| tabular/     |      | - Laplacian/Tenen|      | - SNR & SI-SDR   |      | - Bounded Keyfrm |
| - Health Q   |      | - LAB CLAHE      |      | - MossFormer2 SE |      | - HSV Scene Cuts |
| - PII Luhn   |      | - NAFNet/Restorm |      | - 48 kHz speech  |      | - Farneback Flow |
| - KNN/MICE   |      | - Real-ESRGAN    |      | - 80 Hz highpass |      | - EMA Color Smooth|
| - IF/LOF/SVM |      | - DarkIR/SwinIR  |      | - LUFS / -1 dBTP |      |   (alpha = 0.15) |
| - AST Export |      | - ASC CDL Color  |      | - Buffered mic   |      | - pipeline_video |
+------+-------+      +--------+---------+      +--------+---------+      +--------+---------+
       |                       |                         |                         |
       +-----------------------+-------------------------+-------------------------+
                               |
                               v
+-----------------------------------------------------------------------------------+
|                 UNIFIED STATE OUTPUT & REPRODUCIBLE DELIVERABLES                  |
|   - Standardized @dataclass Contracts (TransformResult / ModuleResult)            |
|   - Versioned Lineage (v0_raw -> v1_privacy -> v2_imputed -> v3_anomaly)          |
|   - Guided modality workspaces (ui/utils_ux.py -> render_tab_guidance_header)     |
|   - Exports: Parquet/CSV/XLSX, 24-bit WAV/MP3/FLAC/OGG, PNG/ZIP, PDF & pipeline.py|
+-----------------------------------------------------------------------------------+
```

### 🔀 Dual-Framework Architecture: Streamlit & FastAPI Integration

Streamlit calls Python processing functions directly: analysts can use the workbench without starting FastAPI. Conversely, React and automation clients can submit an API job and track its `job_id` without opening a Streamlit session.

| Dimension | Streamlit (`app.py`, `ui/`) | FastAPI (`backend/`) |
| :--- | :--- | :--- |
| **Primary role** | Interactive analyst workbench for exploring data, inspecting telemetry, and approving transformations. | ASGI service for clients that upload datasets, submit jobs, and retrieve results. |
| **Execution model** | Most widget interactions rerun the script from top to bottom. `st.session_state` retains dataset versions between reruns; the process reuses cached hardware resources. | Uvicorn runs the ASGI event loop; uploads `await` file reads. `POST /api/v1/process` records a job and uses `BackgroundTasks` to run the worker after sending the response. This is not a durable task queue. |
| **Interface** | [Workbench](http://127.0.0.1:8501); submit a file or a completed browser microphone recording. | [Swagger UI](http://127.0.0.1:8000/docs) and REST endpoints. React polls `GET /api/v1/jobs/{job_id}` for progress; there is no FastAPI WebSocket endpoint. |

#### 🧱 Decoupled Core Architecture Pattern

```text
AutoData-Hub
|-- 1. Presentation
|   |-- Analyst browser -> Streamlit (app.py, ui/)
|   `-- React dashboard or API client -> FastAPI (backend/main.py)
|-- 2. Processing: unified call paths
|   |-- Streamlit -> modules/ & core/ (health, privacy, imputation, anomaly, media)
|   `-- FastAPI job -> ProcessingOrchestrator -> backend/engines/ (delegates to core/ & modules/)
`-- 3. Data and storage contracts
    |-- Workbench -> core/ result dataclasses and immutable versioned datasets
    `-- API jobs -> Tenant-scoped SQLite metadata and artifacts under storage/
```

**State ownership & security.** Workbench modules return dataclasses such as [`ModuleResult` and `TransformResult`](core/schema_inference.py). The [dataset manager](core/dataset_manager.py) enforces strict Tier-2/Tier-3 child path-traversal guards (`_resolve_safe_child`), deep-copied immutable version histories, and SHA-256 deliverable manifests. FastAPI routes enforce constant-time Bearer / `X-API-Key` authentication and `tenant_id` ownership isolation in SQLite (with `/api/v1/health` public and orphaned `PROCESSING` job recovery at startup).

**Unified engines.** Both [`backend/engines/image/`](backend/engines/image/__init__.py) (thin delegation shims to `modules/image/`) and [`backend/engines/tabular/`](backend/engines/tabular/__init__.py) (delegating ingestion, string/date normalization, health auditing, and multi-model KNN/MICE/Auto-CV imputation to `core/ingestion_engine.py`, `modules/health_audit/`, and `modules/imputation/`) share the same deterministic processing core as the Streamlit workbench.

### Engine Consolidation & Current Capability Matrix

| Subsystem | Location | Status | Notes |
| --- | --- | --- | --- |
| **Unified Processing Engines** | `core/`, `modules/`, `backend/engines/` | Implemented & Verified | `backend/engines/image/` delegates to `modules/image/`; `backend/engines/tabular/` delegates ingestion, sanitization, auditing, and imputation to `core/` & `modules/`. |
| **Tabular Hygiene Core** | `modules/tabular/`, `modules/health_audit/`, `modules/privacy/`, `modules/imputation/`, `modules/anomaly/` | Implemented & Verified | Immutable version lineage (`v0_raw` → `v3_anomaly`), CleanML $Q$-Score, PII-first Luhn detection, MICE/KNN/CV-RMSE, rank-calibrated `V ≥ 2/3` IF/LOF/OC-SVM (`N < 100` univariate IQR fallback) |
| **AST Script Synthesizer** | `modules/tabular/synthesizer.py`, `modules/script_gen/exporter.py` | Implemented & Verified | Multi-format AST-sandboxed `pipeline.py` replay (`.csv`, `.tsv`, `.xlsx`, `.xls`, `.parquet`, `.feather`, `.json`, `.jsonl`), explicit action handling, ReportLab `audit_report.pdf` |
| **Vision Core** | `modules/image/`, `ui/tabs_image/` | Implemented & Verified | Classical OpenCV + ONNX Runtime (`NAFNet`, `Restormer`, `Real-ESRGAN`, `SwinIR`, `RealPLKSR`, `DarkIR`) + ASC CDL Color Engine (`ImagePipelineBuffer`, locked pure-Python LRU cache) |
| **Voice Core** | `modules/voice/`, `ui/tabs_voice/` | Requires provisioned weights | Files and buffered microphone recordings share one **MossFormer2_SE_48K** voice engine at 48 kHz, transparent mastering and before/after telemetry. Missing weights or inference failures produce no enhanced deliverable. |
| **Video Temporal Core** | `modules/video/`, `ui/tabs_video/` | Implemented & Verified | **O(1) streaming pipeline**: memory-bounded `cv2.VideoCapture` decoding (`224 MiB` ceiling), `sampled_frames / total_frames` partial coverage telemetry, 3D HSV scene cuts, Farneback flow blur, single-pass EMA ($\alpha=0.15$) |
| **FastAPI Auth & React UI** | `backend/`, `frontend/` | Implemented & Verified | Bearer/`X-API-Key` auth, `tenant_id` isolation, startup job recovery, and Vitest + React Testing Library frontend suite + Vite production build |

---

## 2. Hardware Acceleration & GPU/CPU Conflict Resolution Policy

The image/video engines coordinate PyTorch and ONNX Runtime within one process using [`modules/image/gpu_manager.py`](modules/image/gpu_manager.py). Speech enhancement runs in a separate [ClearVoice worker](modules/voice/enhancer_sota.py), so its checkpoint working directory and allocator settings do not change the image/video runtime.

| Conflict / Risk | Root Cause | Mitigation Policy |
| --- | --- | --- |
| **Streamlit Rerun Thrashing** | Repeated framework imports, provider discovery, and model initialization delay interactive reruns. | Cache discovery per Python process and reuse ONNX sessions by model and provider. Classical OpenCV work does not require initializing CUDA. Separate server workers do not share a GPU context. |
| **Windows WDDM TDR Driver Resets** | Repeated main-thread CUDA context allocations and DLL loading can trigger Windows Display Driver Model Timeout Detection & Recovery (TDR) resets. | `torch` is imported prior to `onnxruntime` and its cached singleton initializes CUDA once. When `torch` already reports CUDA, `ort.preload_dlls()` is skipped because torch has mapped its own CUDA/cuDNN DLLs; a second preload can load mismatched versions. Set `AUTODATA_ORT_PRELOAD_DLLS=1` to force it when running a CUDA ORT build beside a CPU-only torch. `InferenceSession` objects are reused (`max_entries=2`). |
| **CPU Thread Starvation** | Unbounded vision thread pools contend with other work on the host. | Enforces $\text{NumThreads} = \max(1, \min(\text{CPU\_Count} - 1, 4))$ across both `torch.set_num_threads` and `ort.SessionOptions`. |
| **ONNX Provider Fallback Chain** | GPU environments may lack compatible CUDA/cuDNN DLLs or run on CPU-only hosts. | GPU is always first: providers are normalized to `["CUDAExecutionProvider", "CPUExecutionProvider"]` regardless of caller order and cached that way. CPU is the last-resort fallback (or OpenCV/SciPy), and CUDA-enabled `torch` gets `cudnn.benchmark = True`. |

```python
# modules/image/gpu_manager.py
@_bounded_resource_cache(maxsize=1)
def get_cached_hardware_context() -> Mapping[str, Any]:
    """Share read-only discovery within this process; no UI runtime required."""
    return _HardwareSnapshot(_probe_vision_execution_context())

def run_pytorch_vision_forward(model_or_fn, *args, execution_context=None, **kwargs):
    """Execute a PyTorch vision forward pass inside FP16 autocast when CUDA is active."""
    with vision_autocast_context(execution_context):
        return model_or_fn(*args, **kwargs)
```

---

## 3. Multi-Modal Subsystem Deep Dive

### A. Tabular Hygiene Core (`modules/tabular/`, `ui/tabs/`)
- **Health Audit (`modules/health_audit/auditor.py`)**: Computes composite Quality Score $Q$, vectorized missingness, JSON-safe duplicate detection, univariate IQR outlier bounds, and mixed-type mismatches.
- **Privacy & PII Firewall (`modules/privacy/`)**: Combines semantic header inspection with regex + **Luhn (Mod-10) checksum validation** for credit cards, applying deterministic Redaction, Salted SHA-256 Hashing, or Anonymization (`v1_privacy`).
- **Missing Value Imputation (`modules/imputation/`)**: Evaluates `auto_cv` RMSE across `KNNImputer`, `IterativeImputer` (MICE BayesianRidge and RandomForest/MissForest-style non-linear regressors), Mean, Median, and Mode, automatically injecting binary `_is_missing` MNAR indicators when missingness exceeds 15% (`v2_imputed`).
- **Anomaly Ensemble (`modules/anomaly/`)**: Combines **Isolation Forest**, **Local Outlier Factor (LOF)**, and **One-Class SVM** over `RobustScaler`-standardized features with Adaptive 3-Sigma EVT or fixed quantile cutoffs and Winsorization/Pruning mitigation (`v3_anomaly`).
- **AST Pipeline Synthesizer (`modules/tabular/synthesizer.py`, `modules/script_gen/exporter.py`)**: Compiles immutable `TransformationAction` records into AST-validated standalone `pipeline.py` scripts and SHA-256-verified PDF audit reports.
- **Tabular replay:** Tab 5 uses the original local file type (delimited text, Excel, Parquet, Feather, JSON or JSON Lines), not a mandatory CSV copy. Delimited uploads retain their detected encoding and separator. Excel defaults to the first worksheet (`xlrd` for binary `.xls`, `openpyxl` for `.xlsx`). Choose the replay output format independently; `cleaned_dataset.csv` remains the default. Run the downloaded script locally with its input file and required pandas engines. Database-backed runs require a local data export; the script does not embed credentials.

### B. Vision Core (`modules/image/`, `ui/tabs_image/`)
- **Focus & Sharpness (`sharpness_evaluator.py`)**: Computes spatial Laplacian variance $\text{Var}(\nabla^2 I)$, Sobel Tenengrad gradient energy, and mean luminance with auto-degradation alerts.
- **Dual-Tier Restoration (`denoiser.py`, `clahe_contrast.py`, `neural_restoration.py`)**:
  - *Tier-1*: Bilateral / Gaussian denoising + LAB luminance-only CLAHE (preserving chrominance).
  - *Tier-2*: Checksum-verified ONNX Runtime models (`NAFNet`, `Restormer`, `Real-ESRGAN x4`, `SwinIR`, `RealPLKSR`, `UltraSharp V2`, `DAT Nomos8k`) with overlap tiling and audited OpenCV fallback when weights are absent. DarkIR inference requires a separately supplied ONNX export; the published DarkIR checkpoint is PyTorch.
- **Color Balancing & Grading (`color_engine.py`, `tab_color_grading.py`)**: Each edited ZIP member has its own `ImagePipelineBuffer`. Sliders grade a copy of the latest restoration (or raw upload); rerunning restoration reapplies the saved settings. Reset Color removes only the grade. Single and ZIP exports use the same final pixels.
  - `apply_auto_white_balance(image_bgr, method=...)`: Supports `gray_world` ($\mu_{\text{gray}} / \mu_C$) and `max_rgb` ($1.0 / \max I_C$) chromatic scaling.
  - `apply_color_grading(...)`: Non-linear ASC CDL Lift-Gamma-Gain transfer:
    $$I_{\text{out}} = \text{clip}\left((I \cdot (1 - L) + L)^{1 / \Gamma} \cdot G,\ 0,\ 1\right)$$
    with Rec.709 saturation scaling and presets `🎬 Teal & Orange`, `📻 Vintage Film`, `❄️ Cold Cyberpunk`, and `Custom`.

### C. Voice & Speech Core (`modules/voice/`, `ui/tabs_voice/`)
- **Acoustic Telemetry (`audio_metrics.py`)**: Evaluates SNR, zero-mean SI-SDR, estimated PESQ/pystoi STOI, crest factor, RMS/true-peak dBFS, EBU R128 LUFS, and FFT spectrograms.
- **File or microphone**: Upload a recording or record, stop and submit one with the browser microphone control. Both inputs are buffered and processed offline when you run enhancement; there is no live monitor or 20 ms real-time processing path.
- **Speech enhancement**: [`enhance_voice`](modules/voice/pipeline_voice.py) decodes once and runs the single [`MossFormer2_SE_48K`](modules/voice/enhancer_sota.py) model at 48 kHz, with overlapping chunks for longer recordings. Default output is mono at 48 kHz; Python callers can use `preserve_format=True` to retain the source rate and channels. No alternative neural or classical engine runs if the requested model fails.
- **Mastering**: After reconstruction, an 80 Hz high-pass removes rumble. Linked gain targets -16 LUFS where possible without exceeding the -1 dBTP true-peak ceiling. Inspect the raw/enhanced comparison, playback and export only after a successful run. The peak ceiling refers to the mastered PCM, not a guarantee about subsequent lossy encoding.
- **Hardware**: CUDA is used when available; otherwise the same model runs on CPU. Smaller windows on 4 GiB GPUs are a memory target, not a verified whole-process VRAM or latency guarantee. The worker reports the device and PyTorch allocator peaks for a completed run.

### D. Video Temporal Core (`modules/video/`, `ui/tabs_video/`)
- **O(1) Streaming Keyframe Extraction (`keyframe_extractor.py`)**: Sequential `cv2.VideoCapture` decoding with a per-job working-memory budget (`MAX_MEMORY_BUDGET_BYTES`). Native codec allocations, the Python runtime, and concurrent sessions are not an OS-enforced process memory limit.
- **Diagnostic coverage:** The UI and JSON manifest distinguish frames analyzed from frames scanned. A strided scan can reach EOF without analyzing every frame. On an early stop, the denominator is labeled as a container estimate or left unknown. The PNG archive covers only sampled frames; the separately published MP4 covers the full movie. Tier-2 processes one intermediate at a time and falls back to classical processing if its estimated host raster workspace cannot fit. Published files too large for the remaining playback or download budget remain on disk.
- **Scene Cut Detection (`scene_detector.py`)**: L1-normalized 3D HSV color histograms compared via Pearson correlation; flags scene transitions at $d_{\text{corr}}(H_t, H_{t-1}) < 0.65$.
- **Motion vs. Defocus Blur (`temporal_blur.py`)**: Dual-metric classifier combining Laplacian variance $\text{Var}(\nabla^2 I)$ and dense Farneback optical flow magnitude $M_{\text{flow}}$ to distinguish `motion_blur` (low sharpness + high flow) from `defocus_blur` (low sharpness + low flow) and `sharp` frames.
- **EMA Temporal Color Stabilization (`color_engine_video.py`)**: Smooths chromatic gains across frames via Exponential Moving Average ($\alpha = 0.15$, reset at detected scene cuts) to eliminate frame-to-frame flicker.
- **Master Orchestrator (`pipeline_video.py`)**: `process_video_pipeline()` returns standardized `@dataclass` contracts (`VideoTransformResult(TransformResult)` and `ModuleResult`).
- **Playback and downloads**: In **Video Media**, select **Run Video Analysis & Color Pipeline**. In the Video **Export Studio**, **Download Enhanced Media Artifacts** appears directly below the processed player. Download the full `video_processed_1080p.mp4` and, when available, `video_frames_archive.zip` containing the sampled PNGs and their manifest. A successful run replaces the pair in `storage/out/` (or `STORAGE_BASE_DIR/out/`). **Tabular Datasets > 5. Export** is separate: it provides table downloads, audit reports, replay scripts, and run history only.

### E. Standardized In-Tab UX Guidance (`ui/utils_ux.py`)
The Tabular, Vision, Voice and Video workspaces mount `render_tab_guidance_header(title, objective, methodology, deliverable)` to explain the objective, algorithm, and deliverable. Voice includes Speech Enhancement, Telemetry and Export Studio plus guidance for microphone recording.

---

## 4. Mathematical Engine Formulas

1. **CleanML Composite Quality Score ($Q \in [0, 100]$)**:
   $$Q = \max\left(0,\ 100 - \left(w_1 M + w_2 D + w_3 O + w_4 T\right) \cdot 100\right)$$
   with default weights $(w_1, w_2, w_3, w_4) = (0.35, 0.20, 0.25, 0.20)$ and denominator stabilization $\epsilon = 10^{-9}$ (`_safe_ratio` in `modules/health_audit/auditor.py`) so 0-row and 0-column DataFrames yield finite scores without `ZeroDivisionError`.

2. **Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)**:
   $$\tilde{s} = s - \mu_s, \quad \tilde{\hat{s}} = \hat{s} - \mu_{\hat{s}}, \quad s_{\text{target}} = \frac{\langle \tilde{\hat{s}}, \tilde{s} \rangle}{\max(\|\tilde{s}\|_2^2,\ \epsilon_1)} \tilde{s}$$
   $$\text{SI-SDR} = 10 \log_{10} \frac{\max(\|s_{\text{target}}\|_2^2,\ \epsilon_1)}{\max(\|\tilde{\hat{s}} - s_{\text{target}}\|_2^2,\ \epsilon_1)}$$
   using mandatory zero-mean centering and epsilon energy floor $\epsilon_1 = 10^{-10}$ in `modules/voice/audio_metrics.py` (`_EPSILON = 1e-10`).

3. **Calibrated Outlier Consensus ($V \ge 2/3$)**:
   Each detector $m \in \{\text{IF}, \text{LOF}, \text{OC-SVM}\}$ emits oriented scores normalized to $P_m(x_i) \in [0, 1]$, averaged into ensemble score $\bar{P}(x_i) = \frac{1}{M}\sum_{m=1}^M P_m(x_i)$. A record is flagged when both the ensemble threshold and majority consensus hold:
   $$\text{Flag}(x_i) = \mathbb{I}\!\left(\bar{P}(x_i) \ge \tau\right) \land \mathbb{I}\!\left(\sum_{m=1}^{M} \mathbb{I}\!\left(P_m(x_i) \ge 0.5\right) \ge \lceil 0.66 \cdot M \rceil\right)$$

4. **HSV Histogram Scene Cut Correlation**:
   $$d_{\text{corr}}(H_t, H_{t-1}) = \frac{\langle H_t - \bar{H}_t,\ H_{t-1} - \bar{H}_{t-1} \rangle}{\|H_t - \bar{H}_t\|_2 \|H_{t-1} - \bar{H}_{t-1}\|_2} < 0.65 \implies \text{Scene Cut}$$

---

## 5. Quickstart & Installation Guide

> **Environment Rule:** Never install `onnxruntime` (CPU) and `onnxruntime-gpu` (CUDA) in the same virtual environment.

### Prerequisites
- Use **64-bit Python 3.12** for an all-in-one install. The [published `clearvoice==0.1.2` package](https://pypi.org/project/clearvoice/0.1.2/) requires `numpy<2`, `soundfile==0.12.1`, `opencv-python==4.10.0.84` and `librosa==0.10.2.post1`. Its NumPy 1.x dependency has wheels through Python 3.12. On Python 3.11/3.12 the CPU/GPU profiles include ClearVoice and a matched Torch/TorchAudio/TorchVision stack; do not add a second OpenCV distribution.
- A **Python 3.13 host** can still run the workbench and image/video engines. To enable voice there, create a **separate Python 3.11/3.12 environment** with one of the profiles below and set `AUTODATA_VOICE_PYTHON` to its absolute Python executable before starting Streamlit. By default the worker uses the host interpreter. Installing the base `requirements.txt` alone does not install ClearVoice.
- **Node.js 20.19+** (optional, for the React dashboard in `frontend/`).

### Option A: CPU Mode (`requirements-cpu.txt`)

```powershell
# Windows PowerShell
py -3.12 -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv-cpu\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

```bash
# Linux x86-64 (on minimal Debian/Ubuntu images, install libgl1 and libglib2.0-0 for cv2)
python3.12 -m venv .venv-cpu
./.venv-cpu/bin/python -m pip install --upgrade pip setuptools wheel
./.venv-cpu/bin/python -m pip install -r requirements-cpu.txt
```

### Option B: NVIDIA CUDA GPU Mode (`requirements-gpu.txt`)

```powershell
# Windows PowerShell (NVIDIA driver compatible with CUDA 13)
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

### Launch Services

Use the chosen environment's Python for the commands below (or activate it first).

1. **Streamlit Multi-Modal Workspace**:
   ```bash
   python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
   ```
2. **FastAPI Backend + React Frontend (Optional)**:
   ```bash
   python -m uvicorn backend.main:app --env-file .env --host 127.0.0.1 --port 8000
   npm --prefix ./frontend ci && npm --prefix ./frontend run dev -- --host 127.0.0.1
   ```
3. **Provision Optional Vision Models**:
   ```bash
   python -m utils.setup_vision_models
   python -m utils.setup_vision_models --model darkir
   ```
   `--models` is an alias for `--model`; either accepts one or more IDs. DarkIR is opt-in. It downloads the authors' checksum-verified [PyTorch checkpoint](https://huggingface.co/Cidaut/DarkIR) (`DarkIR_384.pt`, CC-BY-4.0). It is not an ONNX export: the ONNX restoration path still requires a separately supplied `darkir.onnx` and otherwise uses the OpenCV fallback.

4. **Provision the Speech Model**: Weights are not bundled. Before enhancing a file or microphone recording, fetch the checkpoint once. Uploading, recording and checking status do not download weights.

   ```bash
   python -m utils.setup_voice_models
   python -m utils.setup_voice_models --check
   ```

   Setup fetches `last_best_checkpoint.pt` (221,552,019 bytes) and its selector `last_best_checkpoint` from the publisher's [pinned Apache-2.0 release](https://huggingface.co/alibabasglab/MossFormer2_SE_48K/tree/eff8c97925c8bec812af707814b3e5d777fd4503). It checks size and SHA-256 before replacing each file. `--force` re-downloads; an interrupted or corrupt transfer does not replace an existing valid file. Both setup and the worker require the exact pair under `storage/models/voice/checkpoints/MossFormer2_SE_48K/`.

   To choose another root, set `AUTODATA_VOICE_MODEL_DIR` in the environment of both setup and the app, or use `python -m utils.setup_voice_models --model-dir /path/to/voice-root` for setup/check. The root must **contain** `checkpoints/`; it is not the `.pt` path. Without an override, the offline check also recognizes the same verified layout under `~/.cache/autodata_hub/voice/`. `--check` exits nonzero for missing, incomplete or corrupt assets and does not require CUDA or ClearVoice to be installed. A valid checkpoint is not proof of inference.

   `python -m utils.setup_models --voice` uses the same provisioner. `--all` also provisions the default vision models;     `--voice --check` checks just voice. No other stored weights are removed.

### Hardware Launch Profiles (PowerShell)

Launch the Streamlit workbench from your provisioned environment. On Windows PowerShell, always invoke the environment's interpreter directly:

```powershell
.\.venv-gpu\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

#### RTX 3060 12GB (CUDA GPU)
Use the launch command above. GPU-first vision/video providers and Tier-2 neural keyframe restoration are enabled automatically when weights are present. For Tier-2 neural workspace headroom, set `VIDEO_MEMORY_BUDGET_MIB=2048` and `VIDEO_CUDA_MEMORY_BUDGET_MIB=1024` in `.env`; otherwise the pipeline stays memory-bounded via classical O(1) streaming.

#### RTX 2050 4GB (CUDA GPU)
Use the same launch command above; GPU-first providers are still enabled automatically. Because VRAM is limited, reduce `VIDEO_MEMORY_BUDGET_MIB` (the auto-tuner clamps to ~768–1024 MiB) and use a higher Frame Stride to stay within the video sampling budget. Tier-2 neural video may fall back to classical processing if its estimated neural workspace exceeds budget.

#### Low-End / Fallback Demo Mode (CPU only)
```powershell
$env:PREFER_GPU="false"; .\.venv-gpu\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```
Forces CPU execution for vision/video/voice. Torch and ONNX fall back to CPU providers and no CUDA context is initialized. Video remains memory-bounded O(1) streaming, and voice enhancement runs the **MossFormer2_SE_48K** engine on CPU. Use this profile on demo machines without an NVIDIA GPU.

## 5. Hardware-Aware `.env` Auto-Tuning for Video Budgets

AutoData-Hub computes video memory/upload/keyframe budgets from `.env` values at runtime. On a new device, run the auto-tuner to set hardware-appropriate defaults:

```powershell
# Preview computed budgets without writing .env
python -m utils.auto_tune_env --dry-run

# Write computed budgets into .env (preserves existing keys/comments)
python -m utils.auto_tune_env
```

The tuner detects system RAM and GPU VRAM, then writes these keys to `.env`:
- `PREFER_GPU` — `"true"` when CUDA VRAM is detected, otherwise `"false"`
- `VIDEO_MEMORY_BUDGET_MIB` — working memory budget for video sampling/analysis (clamped [64, 2048])
- `VIDEO_CUDA_MEMORY_BUDGET_MIB` — optional CUDA workspace ceiling (0 disables CUDA override)
- `VIDEO_MAX_UPLOAD_MIB` — max compressed upload bytes staged (clamped [64, 1024])
- `VIDEO_MAX_KEYFRAMES` — max sampled keyframes retained (clamped [60, 480])

Existing `.env` keys (secrets, `STORAGE_BASE_DIR`, DB URLs) are preserved; updates are written atomically via temp-file + `os.replace`. The Video UI shows the active device, configured budget (MiB), and an actionable hint to run the auto-tuner when Tier-2 neural video falls back due to `neural_workspace_exceeds_budget`.

---

## 6. FastAPI REST Reference

Authoritative OpenAPI specification is served at `http://127.0.0.1:8000/docs` and `/openapi.json`. Browser microphone capture belongs to the Streamlit workspace; it does not expose a FastAPI audio streaming endpoint.

### Authenticated API usage

`GET /api/v1/health` is public. Uploads, datasets (including raw images), jobs (including polling, processed images and exports), and presets require an API token. Before starting FastAPI, configure **one** of these server environment variables with secrets generated for your deployment:

- `AUTODATA_API_TOKEN`: one token for the `default` tenant. Existing data from before tenant isolation belongs to `default`.
- `AUTODATA_API_TOKENS`: a JSON object mapping each token to its tenant, for example `{"<first-generated-token>":"default","<second-generated-token>":"research"}`. Give each client only its own token, not the map.

In the React dashboard, enter the token in **API token** and select **Connect**. The token stays in memory in that tab. **Clear token** or reload to disconnect; reconnect with another token to switch tenants. The dashboard sends `Authorization: Bearer <token>` for protected requests, including image previews and downloads. Never put a token in a URL, a `VITE_` variable, a frontend build, or a log. Use HTTPS outside loopback.

For an automated client, supply its token through your secret manager. This PowerShell example reads it from the client process environment without putting the value in command history:

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/health'
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/datasets' -Headers @{ Authorization = "Bearer $env:AUTODATA_CLIENT_TOKEN" }
```

| Protocol / Method | Endpoint / Channel | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Service health, environment, worker allocation, and upload limit |
| `POST` | `/api/v1/upload` | Upload and classify a tabular or vision dataset |
| `GET` | `/api/v1/datasets` | List uploaded datasets |
| `GET` | `/api/v1/datasets/{dataset_id}` | Retrieve dataset metadata |
| `GET` | `/api/v1/datasets/{dataset_id}/preview` | Paginated tabular preview or vision thumbnail metadata |
| `GET` | `/api/v1/datasets/{dataset_id}/image/{image_name}` | Stream a raw uploaded image asset |
| `GET` | `/api/v1/config/presets` | List built-in and saved processing presets |
| `POST` | `/api/v1/config/presets` | Create a custom processing preset |
| `GET` | `/api/v1/config/presets/{config_id}` | Fetch a specific preset configuration |
| `POST` | `/api/v1/process` | Dispatch a processing job |
| `GET` | `/api/v1/jobs` | List processing jobs |
| `GET` | `/api/v1/jobs/{job_id}` | Poll job lifecycle status and stage progress |
| `GET` | `/api/v1/jobs/{job_id}/benchmarks` | Retrieve stage latency and throughput metrics |
| `GET` | `/api/v1/jobs/{job_id}/quality` | Retrieve pre/post quality comparison report |
| `GET` | `/api/v1/jobs/{job_id}/diff` | Retrieve tabular or visual before/after diff payload |
| `GET` | `/api/v1/jobs/{job_id}/image/{image_name}` | Stream a processed image asset |
| `GET` | `/api/v1/jobs/{job_id}/export` | Export job output (`csv`, `xlsx`, `pdf`, `json`, `png`, `jpg`, `zip`) |
| `GET` | `/api/v1/jobs/{job_id}/download-image` | Download processed vision image |

---

## 7. Testing & Verification

[CI](.github/workflows/ci.yml) installs the full CPU profile on Ubuntu/Python 3.12, runs `pip check`, imports ClearVoice without constructing a model, runs the architecture/security verifier and the full Python suite, then separately runs frontend Vitest and the Vite build. Default speech tests use disposable files and test doubles, not the network, real weights or a GPU. The benchmark profiler is a separate local tool, not a CI performance claim.

```powershell
$env:STORAGE_BASE_DIR = Join-Path $env:TEMP ("autodata-audit-" + [guid]::NewGuid())
$env:PYTHONDONTWRITEBYTECODE = "1"
python verify_codebase.py
python -m pytest tests/ -q --tb=short -p no:cacheprovider
python -m utils.benchmark_profiler
npm.cmd --prefix .\frontend test
npm.cmd --prefix .\frontend run build
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
