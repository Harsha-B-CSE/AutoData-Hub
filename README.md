<div align="center">

# 🔬 AutoData-Hub
### **Privacy-First, Local-First Multimodal Data & AI Preprocessing Platform**

Turn raw spreadsheets, blurry images, and noisy voice recordings into **clean, private, AI-ready assets** — with full hardware acceleration, immutable version lineage, and reproducible audit exports.

[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.66.1-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2013-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Release](https://img.shields.io/badge/Release-v1.0%20Live%20%7C%20Video%20v2.0-10B981?style=for-the-badge)](#)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg?style=for-the-badge)](LICENSE)

</div>

---

## 🌟 Overview (For Everyone)

Before any organization can build reliable analytics, train AI models, or share datasets across teams, **80% of the effort goes into data hygiene** — fixing missing cells, redacting personal customer information (emails, phone numbers, IDs), filtering out corrupted records, sharpening blurry photos, and cleaning background noise from voice clips.

**AutoData-Hub** unifies these workflows into **one visual, local-first workspace** that keeps sensitive files strictly on your machine and outputs **clean data**, a **SHA-256 verified PDF Audit Report**, and a **standalone `pipeline.py` replay script**.

> **Security & Runtime Boundary:** AutoData-Hub is designed for local single-host evaluation and controlled development workflows. Bind services to loopback (`127.0.0.1`) unless fronted by an authenticated reverse proxy.

---

## Quick Start (CPU & GPU)

**Step 1 — Clone and create a virtual environment:**

```powershell
git clone <repository-url>
cd AutoData-Hub
py -3.12 -m venv .venv-cpu   # CPU-only environment
py -3.12 -m venv .venv-gpu   # NVIDIA GPU environment
```

**Step 2 — Install CPU or GPU dependencies (same weights either way):**

```powershell
.\.venv-cpu\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

Both profiles use the **exact same model weights** — only the runtime wheels differ (CPU vs CUDA PyTorch / ONNX Runtime). Never install `onnxruntime` and `onnxruntime-gpu` in the same venv.

**Step 3 — Download vision & voice weights (optional, checksum-verified):**

```powershell
python -m utils.setup_vision_models --all
python -m utils.setup_voice_models
```

Tier-1 OpenCV works immediately even before downloading weights; the classical pipeline needs no downloads, and neural weights only unlock Tier-2 ONNX/PyTorch enhancement.

**Step 4 — Launch the app:**

```powershell
streamlit run app.py
```

---

## 🗺️ Visual Platform Overview

```mermaid
flowchart LR
    subgraph Input["1. Upload Any Data"]
        T["📊 Tabular & SQL<br/>(CSV, Excel, Parquet, JSON, DB)"]
        I["🖼️ Images & Archives<br/>(PNG, JPG, WEBP, ZIP)"]
        V["🎙️ Voice & Audio<br/>(WAV, MP3, FLAC, Mic)"]
        VID["📹 Video Media<br/>(Planned v2.0 · Feature-Gated)"]
    end

    subgraph Engine["2. Hardware-Aware Processing Core"]
        HW["⚡ Singleton GPU / CPU Manager<br/>CUDA First + Automatic CPU Fallback"]
        TE["Tabular 5-Stage Hygiene<br/>Audit → Privacy → Impute → Anomalies"]
        IE["Vision Studio<br/>Focus Triage → AI Restore → ASC CDL Color"]
        VE["Voice Studio<br/>MossFormer2 48kHz → LUFS Mastering"]
    end

    subgraph Output["3. Trusted Deliverables"]
        O1["✅ Clean Datasets & Media"]
        O2["📄 ReportLab PDF Audit Report"]
        O3["⚙️ AST-Verified pipeline.py"]
    end

    T --> HW --> TE --> Output
    I --> HW --> IE --> Output
    V --> HW --> VE --> Output
    VID -. "v2.0 Roadmap" .-> HW
```

---

## 🎯 Modality Support & Release Roadmap

| Modality | Plain-English Benefit | Technical Engine & Capabilities | Status |
| :--- | :--- | :--- | :---: |
| **📊 Tabular Datasets** | Cleans tables, protects customer PII, fills missing values, and flags outliers | CleanML $Q$-Score, Luhn PII Firewall, Auto-CV / MICE / KNN Imputation, 3-Model Anomaly Consensus (`IF + LOF + OC-SVM`), AST `pipeline.py` & PDF Export | ✅ **Live (v1.0)** |
| **🖼️ Image Datasets** | Filters blurry shots, restores noisy/low-res images, and standardizes color | Laplacian/Tenengrad Focus Triage, LAB CLAHE + ONNX Runtime (`NAFNet`, `Restormer`, `Real-ESRGAN`, `SwinIR`, `DarkIR`), ASC CDL Color Grading | ✅ **Live (v1.0)** |
| **🎙️ Voice / Audio** | Removes background noise from audio files or browser mic recordings | **MossFormer2_SE_48K** (48 kHz neural denoising), 80 Hz high-pass + `-16 LUFS` / `-1 dBTP` mastering, SNR & SI-SDR telemetry | ✅ **Live (v1.0)** |
| **📹 Video Media** | Stabilizes frame color, detects scene cuts, and enhances video keyframes | Streaming `cv2.VideoCapture`, HSV scene cuts, Farneback optical flow blur, EMA color smoothing (`ENABLE_VIDEO_TAB=1`) | 🗓️ **Planned (v2.0)** |

---

## 1. System Architecture & Dual-Framework Design

```mermaid
flowchart TB
    subgraph UI["1. Presentation Layer"]
        ST["🖥️ Streamlit Interactive Workbench<br/>(app.py, ui/) — Analyst Exploration"]
        RE["🌐 React Dashboard & API Clients<br/>(frontend/) — Automated Jobs"]
    end

    subgraph API["2. Service & Orchestration Layer"]
        FA["⚡ FastAPI ASGI Service (backend/main.py)<br/>Bearer / X-API-Key Auth + Tenant Isolation"]
        OR["🧭 ProcessingOrchestrator<br/>BackgroundTasks + SQLite Job Tracking"]
    end

    subgraph CORE["3. Unified Processing & Hardware Core"]
        GPU["🎮 Singleton Hardware Manager (modules/image/gpu_manager.py)<br/>CUDA-First Providers + Thread Cap + WDDM TDR Guard"]
        MOD["🧩 Shared Engines (core/ & modules/)<br/>Health Audit · Privacy · Imputation · Anomaly · Vision · Voice · [v2.0 Video]"]
    end

    subgraph STORE["4. Immutable Storage & Contracts"]
        DC["📦 @dataclass Contracts (TransformResult / ModuleResult)"]
        VER["🗂️ Versioned Snapshots (v0_raw → v1_privacy → v2_imputed → v3_anomaly)"]
    end

    ST --> GPU
    RE --> FA --> OR --> GPU
    GPU --> MOD --> DC --> VER
```

### 🔀 Streamlit & FastAPI Integration

Streamlit calls Python processing functions directly so analysts can work interactively without starting FastAPI. Conversely, React and automation clients submit API jobs and poll `job_id` status without opening Streamlit.

| Dimension | Streamlit (`app.py`, `ui/`) | FastAPI (`backend/`) |
| :--- | :--- | :--- |
| **Primary role** | Interactive analyst workbench for exploring data, inspecting telemetry, and approving transformations. | ASGI service for clients that upload datasets, submit jobs, and retrieve results. |
| **Execution model** | Widget interactions rerun top-to-bottom; `st.session_state` retains dataset versions and reuses cached hardware resources. | Uvicorn runs the ASGI event loop; `POST /api/v1/process` records a job and dispatches `BackgroundTasks` workers. |
| **Interface** | [Workbench](http://127.0.0.1:8501) (`127.0.0.1:8501`) | [Swagger UI](http://127.0.0.1:8000/docs) and REST endpoints (`GET /api/v1/jobs/{job_id}`). |

### Engine Consolidation Matrix

| Subsystem | Location | Status | Notes |
| --- | --- | --- | --- |
| **Unified Processing Engines** | `core/`, `modules/`, `backend/engines/` | ✅ Implemented & Verified | `backend/engines/image/` delegates to `modules/image/`; `backend/engines/tabular/` delegates ingestion, sanitization, auditing, and imputation to `core/` & `modules/`. |
| **Tabular Hygiene Core** | `modules/tabular/`, `modules/health_audit/`, `modules/privacy/`, `modules/imputation/`, `modules/anomaly/` | ✅ Implemented & Verified | Immutable version lineage (`v0_raw` → `v3_anomaly`), CleanML $Q$-Score, PII-first Luhn detection, MICE/KNN/CV-RMSE, rank-calibrated `V ≥ 2/3` IF/LOF/OC-SVM (`N < 100` univariate IQR fallback). |
| **AST Script Synthesizer** | `modules/tabular/synthesizer.py`, `modules/script_gen/exporter.py` | ✅ Implemented & Verified | Multi-format AST-sandboxed `pipeline.py` replay (`.csv`, `.tsv`, `.xlsx`, `.xls`, `.parquet`, `.feather`, `.json`, `.jsonl`), ReportLab `audit_report.pdf`. |
| **Vision Core** | `modules/image/`, `ui/tabs_image/` | ✅ Implemented & Verified | Classical OpenCV + ONNX Runtime (`NAFNet`, `Restormer`, `Real-ESRGAN`, `SwinIR`, `RealPLKSR`, `DarkIR`) + ASC CDL Color Engine (`ImagePipelineBuffer`, bounded LRU cache). |
| **Voice Core** | `modules/voice/`, `ui/tabs_voice/` | ✅ Implemented (Weights via setup) | Files and buffered microphone recordings share **MossFormer2_SE_48K** at 48 kHz with transparent mastering and before/after telemetry. |
| **Video Temporal Core** | `modules/video/`, `ui/tabs_video/` | 🗓️ **Planned for v2.0** | Architecture built (`cv2.VideoCapture` streaming, HSV scene cuts, Farneback blur, EMA color smoothing) and gated behind `ENABLE_VIDEO_TAB=1` while finalizing real-time GPU optical flow for v2.0. |
| **FastAPI Auth & React UI** | `backend/`, `frontend/` | ✅ Implemented & Verified | Constant-time Bearer/`X-API-Key` auth, `tenant_id` isolation, startup job recovery, Vitest suite + Vite production build. |

---

## 2. Hardware Acceleration & GPU/CPU Conflict Resolution Policy

```mermaid
flowchart TD
    Start["Job Execution Request"] --> Check{"CUDA Available &<br/>PREFER_GPU != false?"}
    Check -- "Yes (GPU Primary)" --> Torch["1. Load PyTorch CUDA First<br/>(cudnn.benchmark = True)"]
    Torch --> ORT["2. Normalize ONNX Providers:<br/>['CUDAExecutionProvider', 'CPUExecutionProvider']<br/>(Skip duplicate ort.preload_dlls)"]
    Check -- "No / Low VRAM" --> CPU["Fallback to Bounded CPU<br/>Threads = max(1, min(cores - 1, 4))"]
    ORT --> Exec["Execute Pipeline & Release Buffers"]
    CPU --> Exec
```

| Conflict / Risk | Root Cause | Mitigation Policy |
| --- | --- | --- |
| **Streamlit Rerun Thrashing** | Repeated framework imports and model initialization delay interactive reruns. | Cache discovery per Python process (`get_cached_hardware_context`) and reuse ONNX sessions by model and provider (`max_entries=2`). |
| **Windows WDDM TDR Driver Resets** | Repeated main-thread CUDA context allocations and duplicate DLL preloads can trigger Windows TDR resets. | `torch` is imported prior to `onnxruntime` and initializes CUDA once. When `torch` already maps CUDA, `ort.preload_dlls()` is skipped (`AUTODATA_ORT_PRELOAD_DLLS=1` overrides). |
| **CPU Thread Starvation** | Unbounded vision thread pools contend with host responsiveness. | Enforces $\text{NumThreads} = \max(1, \min(\text{CPU\_Count} - 1, 4))$ across both `torch.set_num_threads` and `ort.SessionOptions`. |
| **ONNX Provider Fallback Chain** | Hosts may lack compatible CUDA/cuDNN DLLs or run CPU-only. | GPU is always prioritized first (`["CUDAExecutionProvider", "CPUExecutionProvider"]`) with automatic CPU/OpenCV fallback. |

---

## 3. Multi-Modal Subsystem Deep Dive

### A. Tabular Hygiene Core (`modules/tabular/`, `ui/tabs/`)

```mermaid
flowchart LR
    V0["🟣 v0_raw<br/>Ingested Table"] --> A["🏥 1. Health Audit<br/>Quality Score Q"]
    A --> P["🔒 2. Privacy Firewall<br/>Luhn + Regex + Headers"]
    P --> V1["🟢 v1_privacy"]
    V1 --> I["⚙️ 3. Imputation<br/>Auto-CV / MICE / KNN"]
    I --> V2["🟡 v2_imputed"]
    V2 --> AN["🔍 4. Anomaly Ensemble<br/>IF + LOF + OC-SVM"]
    AN --> V3["🔴 v3_anomaly"]
    V3 --> EX["📤 5. Export<br/>Data + PDF + pipeline.py"]
```

* **Health Audit (`modules/health_audit/auditor.py`)**: Computes composite Quality Score $Q$, vectorized missingness, JSON-safe duplicate detection, univariate IQR outlier bounds, and mixed-type mismatches.
* **Privacy & PII Firewall (`modules/privacy/`)**: Combines semantic header inspection with regex + **Luhn (Mod-10) checksum validation** for credit cards, applying deterministic Redaction, Salted SHA-256 Hashing, or Anonymization (`v1_privacy`).
* **Missing Value Imputation (`modules/imputation/`)**: Evaluates `auto_cv` RMSE across `KNNImputer`, `IterativeImputer` (MICE BayesianRidge and RandomForest/MissForest-style non-linear regressors), Mean, Median, and Mode, injecting binary `_is_missing` MNAR indicators when missingness exceeds 15% (`v2_imputed`).
* **Anomaly Ensemble (`modules/anomaly/`)**: Combines **Isolation Forest**, **Local Outlier Factor (LOF)**, and **One-Class SVM** over `RobustScaler`-standardized features with Adaptive 3-Sigma EVT or fixed quantile cutoffs and Winsorization/Pruning mitigation (`v3_anomaly`).
* **AST Pipeline Synthesizer (`modules/tabular/synthesizer.py`, `modules/script_gen/exporter.py`)**: Compiles immutable `TransformationAction` records into AST-validated standalone `pipeline.py` scripts (retaining original local file format, encoding, and delimiter) and SHA-256-verified PDF audit reports.

### B. Vision Core (`modules/image/`, `ui/tabs_image/`)
* **Focus & Sharpness (`sharpness_evaluator.py`)**: Computes spatial Laplacian variance $\text{Var}(\nabla^2 I)$, Sobel Tenengrad gradient energy, and mean luminance with auto-degradation alerts.
* **Dual-Tier Restoration (`denoiser.py`, `clahe_contrast.py`, `neural_restoration.py`)**:
  * *Tier-1*: Bilateral / Gaussian denoising + LAB luminance-only CLAHE (preserving chrominance).
  * *Tier-2*: Checksum-verified ONNX Runtime models (`NAFNet`, `Restormer`, `Real-ESRGAN x4`, `SwinIR`, `RealPLKSR`, `UltraSharp V2`, `DAT Nomos8k`) with overlap tiling and audited OpenCV fallback when weights are absent.
* **Color Balancing & Grading (`color_engine.py`, `tab_color_grading.py`)**: Each edited ZIP member maintains its own `ImagePipelineBuffer` supporting `gray_world` / `max_rgb` auto white-balance and non-linear ASC CDL Lift-Gamma-Gain transfer:
  $$I_{\text{out}} = \text{clip}\left((I \cdot (1 - L) + L)^{1 / \Gamma} \cdot G,\ 0,\ 1\right)$$

### C. Voice & Speech Core (`modules/voice/`, `ui/tabs_voice/`)
* **Acoustic Telemetry (`audio_metrics.py`)**: Evaluates SNR, zero-mean SI-SDR, estimated PESQ/pystoi STOI, crest factor, RMS/true-peak dBFS, EBU R128 LUFS, and FFT spectrograms.
* **Unified File & Microphone Pipeline (`pipeline_voice.py`, `enhancer_sota.py`)**: Decodes uploaded files or buffered browser microphone recordings and runs **MossFormer2_SE_48K** at 48 kHz with overlapping chunks, followed by an 80 Hz high-pass filter and `-16 LUFS` / `-1 dBTP` mastering.

### D. Video Temporal Core — 🗓️ Planned for v2.0 (`modules/video/`, `ui/tabs_video/`)
> **Release Note:** The streaming video architecture is implemented in `modules/video/` and `ui/tabs_video/`, and is intentionally gated behind `ENABLE_VIDEO_TAB=1` in v1.0 while GPU-native optical flow acceleration is finalized for **v2.0**.
* **O(1) Streaming & Diagnostics**: Bounded `cv2.VideoCapture` decoding (`MAX_MEMORY_BUDGET_BYTES`), 3D HSV histogram scene-cut detection ($d_{\text{corr}} < 0.65$), Farneback optical flow vs. Laplacian blur classification, and single-pass EMA temporal color stabilization ($\alpha = 0.15$).

---

## 4. Mathematical Engine Formulas

1. **CleanML Composite Quality Score ($Q \in [0, 100]$)**:
   $$Q = \max\left(0,\ 100 - \left(w_1 M + w_2 D + w_3 O + w_4 T\right) \cdot 100\right)$$
   with default weights $(w_1, w_2, w_3, w_4) = (0.35, 0.20, 0.25, 0.20)$ and denominator stabilization $\epsilon = 10^{-9}$.

2. **Scale-Invariant Signal-to-Distortion Ratio (SI-SDR)**:
   $$\tilde{s} = s - \mu_s, \quad \tilde{\hat{s}} = \hat{s} - \mu_{\hat{s}}, \quad s_{\text{target}} = \frac{\langle \tilde{\hat{s}}, \tilde{s} \rangle}{\max(\|\tilde{s}\|_2^2,\ \epsilon_1)} \tilde{s}$$
   $$\text{SI-SDR} = 10 \log_{10} \frac{\max(\|s_{\text{target}}\|_2^2,\ \epsilon_1)}{\max(\|\tilde{\hat{s}} - s_{\text{target}}\|_2^2,\ \epsilon_1)}, \quad \epsilon_1 = 10^{-10}$$

3. **Calibrated Outlier Consensus ($V \ge 2/3$)**:
   $$\text{Flag}(x_i) = \mathbb{I}\!\left(\bar{P}(x_i) \ge \tau\right) \land \mathbb{I}\!\left(\sum_{m=1}^{M} \mathbb{I}\!\left(P_m(x_i) \ge 0.5\right) \ge \lceil 0.66 \cdot M \rceil\right)$$

4. **HSV Histogram Scene Cut Correlation**:
   $$d_{\text{corr}}(H_t, H_{t-1}) = \frac{\langle H_t - \bar{H}_t,\ H_{t-1} - \bar{H}_{t-1} \rangle}{\|H_t - \bar{H}_t\|_2 \|H_{t-1} - \bar{H}_{t-1}\|_2} < 0.65 \implies \text{Scene Cut}$$

---

## 5. Quickstart & Installation Guide

> **Environment Rule:** Never install `onnxruntime` (CPU) and `onnxruntime-gpu` (CUDA) in the same virtual environment.

### Prerequisites
* **Python 3.12 (64-bit)** recommended for an all-in-one install (`clearvoice==0.1.2` requires `numpy<2`). On a Python 3.13 host, set `AUTODATA_VOICE_PYTHON` to a separate Python 3.11/3.12 environment if needed.
* **Node.js 20.19+** (optional, for the React dashboard in `frontend/`).

### Option A: NVIDIA CUDA GPU Mode (`requirements-gpu.txt`)
```powershell
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

### Option B: CPU Mode (`requirements-cpu.txt`)
```powershell
py -3.12 -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv-cpu\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

### Launch Services

1. **Streamlit Multi-Modal Workspace (Tabular, Image, Voice)**:
   ```powershell
   .\.venv-gpu\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
   ```
   *(Optional: Preview the v2.0 Video workspace locally via `$env:ENABLE_VIDEO_TAB="1"` before launching.)*

2. **FastAPI Backend + React Frontend (Optional)**:
   ```bash
   python -m uvicorn backend.main:app --env-file .env --host 127.0.0.1 --port 8000
   npm --prefix ./frontend ci && npm --prefix ./frontend run dev -- --host 127.0.0.1
   ```

3. **Provision Optional Vision & Speech Weights**:
   ```bash
   python -m utils.setup_vision_models
   python -m utils.setup_voice_models
   python -m utils.setup_voice_models --check
   ```

### Hardware Launch Profiles & `.env` Auto-Tuning

```powershell
# Auto-detect RAM & GPU VRAM and write safe hardware budgets to .env
python -m utils.auto_tune_env

# Force CPU-only demo mode on machines without an NVIDIA GPU
$env:PREFER_GPU="false"; .\.venv-gpu\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

---

## 6. FastAPI REST Reference

Authoritative OpenAPI specification is served at `http://127.0.0.1:8000/docs` and `/openapi.json`. `GET /api/v1/health` is public; all dataset, job, and export routes require `Authorization: Bearer <token>` or `X-API-Key` configured via `AUTODATA_API_TOKEN` or `AUTODATA_API_TOKENS`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Service health, environment, worker allocation, and upload limit |
| `POST` | `/api/v1/upload` | Upload and classify a tabular or vision dataset |
| `GET` | `/api/v1/datasets` | List uploaded datasets (`GET /{dataset_id}`, `/{dataset_id}/preview`, `/{dataset_id}/image/{image_name}`) |
| `GET` / `POST` | `/api/v1/config/presets` | List or create custom processing presets (`GET /{config_id}`) |
| `POST` | `/api/v1/process` | Dispatch a processing job |
| `GET` | `/api/v1/jobs` | List jobs and poll status (`/{job_id}`, `/benchmarks`, `/quality`, `/diff`, `/image/{image_name}`) |
| `GET` | `/api/v1/jobs/{job_id}/export` | Export job output (`csv`, `xlsx`, `pdf`, `json`, `png`, `jpg`, `zip`) or `/download-image` |

---

## 7. Testing & Verification

[CI](.github/workflows/ci.yml) runs `pip check`, codebase architecture/security verification, the Python test suite, and the frontend Vitest + Vite build:

```powershell
$env:STORAGE_BASE_DIR = Join-Path$env:TEMP ("autodata-audit-" + [guid]::NewGuid())
$env:PYTHONDONTWRITEBYTECODE = "1"
python verify_codebase.py
python -m pytest tests/ -k "not video" -q --tb=short -p no:cacheprovider
npm.cmd --prefix .\frontend test
npm.cmd --prefix .\frontend run build
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).