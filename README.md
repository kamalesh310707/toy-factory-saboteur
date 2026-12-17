# The Toy Factory Saboteur

**Defect-label-free anomaly detection for industrial visual inspection powered by frozen DINOv2-S, OpenCV, FastAPI, and SQLite — built for HackNorth.**

The Toy Factory Saboteur learns what a normal, defect-free product looks like from ~15 seconds of normal frames (or uploaded reference images), builds a bounded patch-level memory bank, and inspects incoming products for previously unseen defects—producing anomaly heatmaps, bounding boxes, severity grades, glare warnings, and `PASS` / `REJECT` / `OOD` verdicts without requiring labeled defect training data.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Proposed Solution](#proposed-solution)
3. [System Architecture](#system-architecture)
4. [Technology Stack](#technology-stack)
5. [Detailed Feature List](#detailed-feature-list)
6. [Installation and Execution Steps](#installation-and-execution-steps)
7. [API Documentation](#api-documentation)
8. [Screenshots of the Working Dashboard](#screenshots-of-the-working-dashboard)
9. [Testing Instructions](#testing-instructions)
10. [Limitations and Future Scope](#limitations-and-future-scope)
11. [Team Members and Contributions](#team-members-and-contributions)
12. [Dataset and Model Acknowledgements](#dataset-and-model-acknowledgements)

---

## Problem Statement

Conventional supervised defect classifiers struggle on real manufacturing and toy assembly lines for three reasons:
1. **Unseen defect scarcity:** Factories rarely have large, labeled datasets of every scratch, missing part, discoloration, or assembly flaw before production begins.
2. **SKU turnover:** Introducing a new toy or product revision forces costly data collection and model retraining.
3. **Environmental sensitivity:** Specular glare on glossy plastics/metals and ambient lighting shifts often trigger false rejects in naive pixel or edge-based heuristics.

---

## Proposed Solution

Instead of training a defect classifier, **The Toy Factory Saboteur** models *normality* using self-supervised Vision Transformer representations:
1. **~15-Second Normal Enrollment:** Collect defect-free reference frames via live camera capture or file upload.
2. **Illumination & Glare Separation:** Crop the configurable center ROI, flag specular highlights in LAB color space (`L >= 245`), and normalize luminance using CLAHE (`clipLimit=2.0`) before resizing to `336×336` RGB.
3. **Frozen Multi-Layer DINOv2-S Embeddings:** Extract CLS-stripped spatial patch tokens (`24×24 = 576` patches × `384` dims) from transformer blocks `8` and `11` of `vit_small_patch14_dinov2`.
4. **Bounded Memory Bank + Holdout Calibration:** L2-normalize patch vectors separately per layer (`256` vectors/frame max, `20,000` vectors/layer max), split `20%` of whole frames as a calibration holdout, and persist generations atomically with SHA-256 checksums.
5. **Glare-Aware Localization & Verdicts:** Score incoming frames via nearest-neighbor cosine distance, distinguish localized `REJECT` anomalies from global `OOD` shifts, suppress glare-dominated patches from false defect alerts, upsample/smooth heatmaps, and extract connected-component bounding boxes.

---

## System Architecture

```mermaid
flowchart LR
    A["Camera / Image Upload"] --> B["preprocess.py\nROI Crop + LAB Glare Mask\n+ CLAHE + 336x336 RGB"]
    B --> C["engine_dinov2.py\nFrozen DINOv2-S (vit_small_patch14_dinov2)\nBlocks 8 & 11 -> (B, 576, 384)"]
    C -->|Enrollment Mode| D["memory_bank.py\nL2 Normalize + Balanced Sampling\n80% Train Bank / 20% Holdout"]
    D --> E["postprocess.py\nHoldout Threshold Calibration\n(Normal Ref, Reject, OOD)"]
    C -->|Inspection Mode| F["postprocess.py\nCosine Similarity vs. Memory Bank\n+ Glare Suppression"]
    E --> F
    F --> G["Heatmap Upsampling + Smoothing\nConnected Components + Severity"]
    G --> H["Verdict: PASS | REJECT | OOD"]
    H --> I["audit_db.py\nSQLite Audit Trail + CSV Export"]
    H --> J["main.py (FastAPI)\nREST API + Static UI"]
    J --> K["frontend/\nVanilla HTML / CSS / JS Dashboard"]
```

### Repository Layout

```text
ToyFactorySaboteur/
├── docs/screenshots/       # Real captures from the live FastAPI + Chrome dashboard
├── frontend/               # Decoupled vanilla HTML/CSS/JS operator dashboard
│   ├── index.html
│   ├── style.css
│   └── app.js
├── tests/                  # Automated pytest unit & API integration suite (84 tests)
│   ├── test_audit_db.py
│   ├── test_backend_api.py
│   ├── test_engine_dinov2.py
│   ├── test_memory_bank.py
│   ├── test_postprocess.py
│   └── test_preprocess.py
├── audit_db.py             # SQLite products, calibrations, inspections, stats & CSV export
├── benchmark.py            # Standalone CLI profiling stub (live stats via /api/benchmarks)
├── check_environment.py    # Python, PyTorch, OpenCV, CUDA, and dependency check script
├── config.py               # Centralized ModelConfig, PreprocessConfig, ScoringConfig, AppConfig
├── engine_dinov2.py        # Lazy-loaded frozen DINOv2-S intermediate feature extractor
├── main.py                 # FastAPI server, serialized inference, Swagger & static serving
├── memory_bank.py          # Bounded memory bank + SHA-256 generation-based atomic persistence
├── postprocess.py          # Spatial anomaly maps, calibration, heatmaps, boxes, severity & verdicts
├── preprocess.py           # Image validation, ROI crop, LAB glare detection, CLAHE & tensor prep
└── requirements.txt
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning & Vision** | Python 3.12, PyTorch, torchvision, `timm` (`vit_small_patch14_dinov2` / `lvd142m`), OpenCV, NumPy, Pillow |
| **Backend & Persistence** | FastAPI, Uvicorn, Pydantic, SQLite (WAL mode, parameterized SQL) |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (Canvas 2D overlay rendering, `getUserMedia` camera API) |
| **Testing & Tooling** | pytest, FastAPI `TestClient`, `check_environment.py` |

---

## Detailed Feature List

- **Label-Free Normal Calibration:** Supports multi-file upload, single-frame camera capture, and a timed 15-second camera capture loop with live progress feedback; marks calibration confirmed only after backend completion.
- **DroidCam Phone Camera Priority:** Enumerates video devices via `enumerateDevices()`, prefers `"DroidCam"` virtual cameras (`DroidCam Video`, `DroidCam Source 2`, `DroidCam Source 3`) as the primary inspection camera, supports clean live camera switching, and falls back gracefully when DroidCam is disconnected.
- **Frozen Multi-Layer DINOv2-S Engine:** Lazy-initialized `vit_small_patch14_dinov2` (`336×336`, patch size `14`, `576` spatial tokens, `384`-d embeddings) extracting normalized block `8` and `11` patch features without CLS tokens, with automatic CUDA → CPU fallback.
- **Bounded Generation-Based Memory Bank:** Enforces `max_vectors_per_frame = 256` and `max_memory_bank_vectors_per_layer = 20000` with deterministic frame-level `20%` calibration holdout and atomic `<root>/generations/<id>/` + `CURRENT` manifest persistence verified by SHA-256 checksums.
- **Glare vs. Defect Separation:** Computes LAB `L >= 245` glare percentage and warning flags (`>= 5%` warn, `>= 15%` excessive) independently so specular reflections are not misclassified as defects.
- **Localized `REJECT` vs. Global `OOD` Logic:** Localized anomalies with high peak scores (`> ood_threshold`) remain `REJECT` when the majority of non-glare patches match normality (`median <= reject_threshold`); global distribution shifts trigger `OOD` (`CRITICAL`).
- **Visual Localization & Severity Grading:** Bilinear upsampling + Gaussian smoothing (`sigma = 4.0`), connected-component bounding boxes filtered by `min_defect_area_px = 150`, interactive heatmap opacity/box toggles, and severity grades (`NONE`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
- **Audit Logging & Sample-Free UI States:** Logs products/SKUs, calibration sessions, and inspections (no raw image binaries) in SQLite with verdict filters, search, CSV export, and honest `"Not measured yet"` / empty states when no records exist.

---

## Installation and Execution Steps

### Prerequisites
- Windows 10/11 (PowerShell), Python 3.10–3.12 (verified on Python `3.12.10`), and ~16 GB RAM recommended.
- NVIDIA GPU optional (automatic CPU fallback is supported).

### Setup (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/Dhanashree-795/ToyFactorySaboteur.git
cd ToyFactorySaboteur

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install PyTorch (CPU-only build shown; use cu121 index URL if CUDA GPU is available)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Install remaining dependencies
pip install -r requirements.txt

# 5. Verify installed environment and dependencies
python check_environment.py
```

### Run the Application

```powershell
.\.venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000
```

- **Operator Dashboard:** http://127.0.0.1:8000
- **Swagger / OpenAPI Docs:** http://127.0.0.1:8000/docs

> **First-Run Weight Note:** Pretrained `vit_small_patch14_dinov2.lvd142m` weights are not bundled in Git. The first live calibration/inspection requires network access (or a pre-populated HuggingFace/torch cache) to download weights; if unavailable, the API returns HTTP `503 Service Unavailable`.

### DroidCam (Android Phone Camera) Setup

1. Install **DroidCam** on your Android phone and the **DroidCam Windows Client** on your laptop.
2. Connect via Wi-Fi or USB debugging and click **Start** in the DroidCam Windows Client so your phone feed is active (ensure no other video app is locking the camera).
3. Open **http://127.0.0.1:8000/#inspect** in Chrome or Edge.
4. Click **Detect Cameras** (or **Start Camera**) and grant browser camera permission—the dashboard automatically selects **`DroidCam (Android Phone)`** when detected (`DroidCam Video`, `DroidCam Source 2`, `DroidCam Source 3`) and lets you switch manually to your laptop webcam or fall back gracefully if DroidCam is disconnected.

---

## API Documentation

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend health, DINOv2-S lazy-load status, active device (`cpu`/`cuda`), and calibration status |
| `GET` | `/api/stats` | Actual SQLite counts (`total`, `pass`, `reject`, `ood`) and active calibration metadata |
| `POST` | `/api/calibrate` | Multipart form (`product_name`, `files` ≥ 2) — preprocesses normal frames, builds memory bank, calibrates holdout thresholds, saves generation & SQLite record |
| `POST` | `/api/inspect` | Multipart form (`file`, optional `product_name`) — runs preprocessing, DINOv2-S, anomaly scoring, heatmap/box localization, and logs to SQLite (`409` if uncalibrated, `503` if weights unavailable) |
| `GET` | `/api/history` | Paginated SQLite audit records with `verdict`, `search`, `limit`, and `offset` query params |
| `GET` | `/api/history/export` | Downloads filtered inspection records as CSV (`toy_factory_saboteur_audit.csv`) |
| `GET` | `/api/benchmarks` | Observed average per-stage latencies, FPS throughput, memory-bank size, device, and score trend (`null` until inspections are recorded) |
| `GET` | `/api/architecture` | Returns the 8-stage pipeline definition and active `config.py` settings |
| `GET` | `/` | Serves the static vanilla HTML/CSS/JS frontend |

---

## Screenshots of the Working Dashboard

*(Captured directly from the live `uvicorn` FastAPI server + headless Chrome with an empty SQLite database—no fabricated metrics or synthetic history rows.)*

### Overview Dashboard
![Overview Dashboard](docs/screenshots/overview.png)

### Live Inspection
![Live Inspection](docs/screenshots/live-inspection.png)

### 15-Second Normal Calibration
![Calibration](docs/screenshots/calibration.png)

### Inspection History (Sample-Free Empty State)
![Inspection History](docs/screenshots/history.png)

### Analytics & Benchmarks (`Not measured yet` Empty State)
![Analytics and Benchmarks](docs/screenshots/analytics.png)

### System Architecture
![System Architecture](docs/screenshots/architecture.png)

---

## Testing Instructions

All automated tests run completely offline using synthetic images/tensors and lightweight dummy/offline ViT models (no weights are downloaded during `pytest`):

```powershell
# Run the full test suite
.\.venv\Scripts\python.exe -m pytest -v

# Run module-specific suites
.\.venv\Scripts\python.exe -m pytest -v tests/test_preprocess.py
.\.venv\Scripts\python.exe -m pytest -v tests/test_engine_dinov2.py
.\.venv\Scripts\python.exe -m pytest -v tests/test_memory_bank.py
.\.venv\Scripts\python.exe -m pytest -v tests/test_postprocess.py
.\.venv\Scripts\python.exe -m pytest -v tests/test_audit_db.py
.\.venv\Scripts\python.exe -m pytest -v tests/test_backend_api.py
```

Verify Python bytecode compilation and frontend JavaScript syntax:

```powershell
.\.venv\Scripts\python.exe -m py_compile config.py preprocess.py engine_dinov2.py memory_bank.py postprocess.py audit_db.py main.py benchmark.py check_environment.py
node --check frontend/app.js
```

---

## Limitations and Future Scope

### Current Limitations
1. **CPU-only inference latency:** On machines without an NVIDIA CUDA GPU, DINOv2-S executes on CPU (`device="cpu"`), yielding higher per-frame inference latency than GPU execution.
2. **Pretrained weight availability:** `vit_small_patch14_dinov2.lvd142m` weights are fetched via `timm` on first live run; fully air-gapped environments require pre-caching weights first.
3. **Rotation augmentation not yet expanded in `/api/calibrate`:** `ModelConfig.num_rotations = 8` is defined in `config.py`, while `/api/calibrate` currently enrolls uploaded/captured frames directly to keep CPU enrollment fast.
4. **Standalone `benchmark.py` CLI:** `benchmark.py` remains a stub; live observed timings are tracked via SQLite and `GET /api/benchmarks`.
5. **Glare occlusion trade-off:** Specular-dominated patches (`L >= 245` over `>= 50%` patch area) are suppressed from defect scoring so glare does not trigger false rejects, meaning defects completely obscured by intense glare may be masked.

### Future Scope
- Enable configurable 8-orientation rotation augmentation during enrollment for rotation-invariant normal banks.
- Implement the standalone `benchmark.py` CLI stress-test harness for repeatable hardware profiling.
- Support multi-SKU bank switching directly from the UI and optional INT8/ONNX CPU acceleration.

---

## Team Members and Contributions

| Member | Role & Contributions |
| :--- | :--- |
| **Dhanashree** (`Dhanashree-795`) | Project owner and primary developer — architecture design, preprocessing (`preprocess.py`), DINOv2-S extractor (`engine_dinov2.py`), generation-based memory bank (`memory_bank.py`), anomaly postprocessing (`postprocess.py`), SQLite audit DB (`audit_db.py`), FastAPI backend (`main.py`), frontend dashboard (`frontend/`), and test suite (`tests/`). |

*(Additional HackNorth collaborators can be added here as the team expands.)*

---

## Benchmark Results (`artifacts/benchmarks.csv`)

Measured on **NVIDIA GeForce RTX 2050** (`cuda`, `fp16-amp`). Each model runs at its standard resolution (`256×256` for CAE, `224×224` for PatchCore, `336×336` for DINOv2-S).

| Model | Category | Setting | Image AUROC | Pixel AUROC | Median Latency (ms) | Peak VRAM (MB) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Tier 1 CAE (`baseline_cae.py`) | `bottle` | Full `train/good` (50 ep) | 0.9302 | 0.8777 | 2.957 | 479.94 |
| Tier 1 CAE (`baseline_cae.py`) | `hazelnut` | Full `train/good` (50 ep) | 0.9218 | 0.9692 | 4.842 | 479.81 |
| Tier 1 CAE (`baseline_cae.py`) | `metal_nut` | Full `train/good` (50 ep) | 0.5924 | 0.7551 | 5.389 | 479.31 |
| Tier 1 CAE (`baseline_cae.py`) | `cable` | Full `train/good` (50 ep) | 0.5330 | 0.5767 | 5.394 | 479.31 |
| Tier 2 PatchCore (`engine_patchcore.py`) | `bottle` | Full `train/good` (10% coreset) | 1.0000 | 0.9841 | 32.954 | 765.28 |
| Tier 3 DINOv2-S (`benchmark.py`) | `bottle` | Full `train/good` | 1.0000 | 0.9877 | 126.482 | 456.90 |
| Tier 3 DINOv2-S (`benchmark.py`) | `bottle` | 15-shot | 1.0000 | 0.9874 | 50.236 | 128.96 |
| Tier 3 DINOv2-S (`benchmark.py`) | `hazelnut` | 15-shot | 0.9929 | 0.9903 | 145.376 | 333.50 |
| Tier 3 DINOv2-S (`benchmark.py`) | `metal_nut` | 15-shot | 1.0000 | 0.9317 | 118.390 | 306.45 |
| Tier 3 DINOv2-S (`benchmark.py`) | `cable` | 15-shot | 0.9155 | 0.9619 | 53.225 | 333.50 |

---

## Dataset, Citations, Licences, and Acknowledgements

- **MVTec AD Dataset:** Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. Licence: **CC BY-NC-SA 4.0** (non-commercial).
- **DINOv2:** Oquab, M. et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision* (`vit_small_patch14_dinov2.lvd142m`, weights loaded via `timm`; subject to the DINOv2 / Meta AI model-card licence).
- **PatchCore:** Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.
- **AnomalyDINO:** Damm, S. et al. (2024). *AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2*.
- **Libraries:** PyTorch, `timm`, OpenCV (`opencv-python`), FastAPI, Uvicorn, NumPy, SciPy, scikit-learn, Pillow, SQLite, and pytest.
- **AI Tools Used:** Antigravity (Gemini) for code implementation, integration, and testing; Claude (Anthropic) for Blueprint v3 review and drafting.
- **Built for HackNorth:** Designed for defect-label-free normal-only enrollment on live or user-provided product images.
