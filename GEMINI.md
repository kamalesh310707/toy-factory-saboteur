# Project Guidelines — The Toy Factory Saboteur

## Naming Rule
- Always describe this system as **defect-label-free** anomaly detection (never use **"zero-shot"**).

## Hardware & Runtime Constraints
- **Target GPU:** CUDA GPU with **4 GB VRAM** (RTX 2050 class), with automatic CPU fallback.
- **Precision:** Use **FP16** inference where applicable to stay within the 4 GB VRAM budget.
- **No FAISS dependency:** Nearest-neighbor cosine-distance scoring is performed directly with PyTorch/NumPy against bounded per-layer memory banks (`max_memory_bank_vectors_per_layer = 20000`, `max_vectors_per_frame = 256` in `config.py`). Do not introduce `faiss`.

## Repository Layout
Keep the current **flat repository layout** at the project root. **Do not reorganize modules into `backend/` unless explicitly asked.**

- `config.py` — Centralized `ModelConfig`, `PreprocessConfig`, `ScoringConfig`, and `AppConfig`
- `main.py` — FastAPI server, serialized inference (`BackendRuntimeState`), REST endpoints, static serving
- `engine_dinov2.py` — Lazy-loaded frozen DINOv2-S (`vit_small_patch14_dinov2`) intermediate patch-token extractor (blocks `8` and `11`)
- `memory_bank.py` — Bounded L2-normalized per-layer memory bank, 20% holdout split, SHA-256 generation persistence
- `postprocess.py` — Cosine-distance anomaly maps, holdout threshold calibration, glare-aware localization, heatmaps, and `PASS` / `REJECT` / `OOD` verdicts
- `preprocess.py` — Image validation, ROI crop, LAB glare detection, CLAHE, and tensor preparation
- `audit_db.py` — SQLite audit trail and CSV export
- `check_environment.py` — Environment and dependency verification script
- `benchmark.py` — Standalone profiling stub
- `frontend/` — Vanilla HTML/CSS/JS operator dashboard
- `tests/` — Pytest unit and API integration suite (`test_audit_db.py`, `test_backend_api.py`, `test_engine_dinov2.py`, `test_memory_bank.py`, `test_postprocess.py`, `test_preprocess.py`)
- `data/` — Runtime SQLite DB (`data/audit.db`) and persisted memory banks (`data/memory_banks`)

## Testing
Run the full test suite from the repository root with:

```powershell
pytest tests/
```
