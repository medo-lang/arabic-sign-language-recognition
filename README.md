<div align="center">
  <img src="web/favicon.png" alt="Arabic Sign Language Recognition System Logo" width="80" />
  <h1>Arabic Sign Language Recognition System</h1>
  <p>
    An end-to-end Arabic Sign Language (ArSL) recognition pipeline and dark-mode Web Studio built with <strong>PyTorch, MediaPipe Holistic, and OpenCV</strong>—classifying 100 sign glosses across 3 signers from the <strong>KArSL</strong> dataset using nose/wrist-centered 225-D keypoints and a stacked Bidirectional LSTM (<code>SignBiLSTM</code>).
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
    <img src="https://img.shields.io/badge/PyTorch-SignBiLSTM-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch SignBiLSTM" />
    <img src="https://img.shields.io/badge/MediaPipe-0.10.21-0097A7" alt="MediaPipe 0.10.21" />
    <img src="https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV 4.11" />
    <img src="https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white" alt="NumPy 1.26" />
    <img src="https://img.shields.io/badge/Unittest-13%20Passed-10B981" alt="Unittest 13 Passed" />
  </p>
  <p>
    Achieved <strong>98.875% test accuracy</strong> across <strong>2,400 test sequences</strong> and <strong>100 Arabic sign classes</strong>.
  </p>
</div>

---

## Web Workstation Showcase

| Live Prediction, Keyframe Landmarks & Session Log | Searchable Bilingual Vocabulary (`KArSL-100`) |
| :---: | :---: |
| ![Web Studio Overview](assets/ui_overview.png) | ![Vocabulary Search Modal](assets/ui_vocabulary.png) |
| *Live inference on `samples/skel.mp4` displaying Top-3 softmax distribution (`هيكل عظمي / Skeleton · 95.7%`), detected `POSE + HANDS` Holistic landmark preview, latency telemetry, and session history.* | *Built-in Arabic & English vocabulary explorer indexing all 100 supported KArSL signs (`#0071`–`#0170`) with instant bilingual filtering.* |

---

## Key Capabilities

- **Translation-Invariant Holistic Keypoints (`src/keypoints.py`):** Extracts `33` pose landmarks (`99` dims) centered relative to the nose and `21` left-hand + `21` right-hand landmarks (`63 + 63` dims) centered relative to each wrist, producing a `225`-dimensional descriptor per frame.
- **Fixed-Length Sequence Standardization (`src/pipeline.py`):** Samples up to `48` frames per video (`f_avg = 48` from dataset EDA) and pads shorter clips by repeating the final frame to match training preprocessing.
- **Stacked Bidirectional LSTM Classifier (`src/model.py`):** Two-layer `BiLSTM` (`hidden_size=64` per direction → `128` concatenated final states) followed by `Linear(128, 32)` + `ReLU` and `Linear(32, 100)` (`255,748` trainable parameters).
- **Zero-Dependency Dark Web Studio (`app.py`, `web/`):** Built with Python's `ThreadingHTTPServer`, semantic HTML5, flat-pane dark CSS3, and Vanilla ES6+ JavaScript—supporting drag-and-drop video upload (`.mp4`, `.avi`, `.mov`, `.mkv`), one-click `skel.mp4` demo, annotated `POSE + HANDS` keyframe rendering, bilingual glossary search, and session logs.

---

## Pipeline Architecture

```text
Input Sign Video (.mp4 / .avi / .mov / .mkv)
  └─► 1. Holistic Landmark Extraction   (src/keypoints.py)
        │  MediaPipe Holistic (min_detection=0.5, min_tracking=0.5)
        │  Pose (33×3) − nose, Left Hand (21×3) − lh_wrist, Right Hand (21×3) − rh_wrist → 225-D/frame
        ▼
      2. Temporal Sequence Padding      (src/pipeline.py)
        │  Truncate > 48 frames or repeat-last-frame pad < 48 frames → Tensor (1, 48, 225)
        ▼
      3. SignBiLSTM Sequence Classifier (src/model.py)
        │  2-Layer BiLSTM (225 → 64×2) → cat(h_fwd, h_bwd) → FC(128→32) + ReLU → FC(32→100) → Softmax
        ▼
      4. Studio Response & Visual Proof (app.py / web/)
           Top-3 Arabic & English predictions, SignID, latency, and annotated Pose + Hands keyframe JPEG
```

---

## Dataset & Training Benchmark (`KArSL-100`, 3 Signers)

Trained and evaluated in [`notebooks/BiLSTM_3_signers_pytorch.ipynb`](notebooks/BiLSTM_3_signers_pytorch.ipynb) on SignIDs `0071`–`0170` from [`data/KARSL-502_Labels.xlsx`](data/KARSL-502_Labels.xlsx) across signers `1`, `2`, and `3`:

| Metric / Split | Value |
| :--- | :--- |
| **Sign Classes (`KArSL-100`)** | **100** (`SignID` `0071`–`0170`) |
| **Training Set (`80%` split)** | `(10173, 48, 225)` |
| **Validation Set (`20%` split)** | `(2544, 48, 225)` |
| **Test Set** | `(2400, 48, 225)` |
| **Train Loss / Accuracy** | `0.0031` / **99.92%** |
| **Test Loss / Accuracy** | `0.0497` / **98.875%** |
| **Model Parameters (`SignBiLSTM`)** | **255,748** |
| **Automated Test Suite (`unittest`)** | **13 / 13 Passed** |

---

## Quick Start & API Reference

### 1. Install Dependencies (Python 3.12)

```powershell
py -3.12 -m pip install -r requirements.txt
```

### 2. Launch the Web Studio

```powershell
py -3.12 app.py
```

*(Or use `py -3.12 gui.py` as a compatibility alias.)*  
The server starts on **`http://127.0.0.1:8000`** and opens your browser automatically.

### 3. Python API

```python
from src.pipeline import run_full_analysis

result = run_full_analysis("samples/skel.mp4")
top = result["predictions"][0]
print(f"#{top['id']:04d} {top['word']} ({top['english']}) - {top['prob']:.1%}")
```

### 4. REST API Endpoints (`app.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Web Studio (`web/index.html`) |
| `GET` | `/api/health` | Reports backend readiness, class count, and compute device |
| `GET` | `/api/info` | Returns model metadata and all `100` Arabic/English vocabulary entries |
| `POST` | `/api/analyze` | Accepts raw video bytes (`X-Filename` header) and returns Top-3 predictions + keyframe preview |
| `POST` | `/api/analyze?sample=1` | Runs inference on the bundled [`samples/skel.mp4`](samples/skel.mp4) demo video |

### 5. Run the Test Suite

```powershell
py -3.12 -m unittest discover -s tests -v
```

---

## Project Structure

```text
arabic-sign-language-recognition/
├── app.py                          # ThreadingHTTPServer backend serving web/ and /api/* endpoints
├── gui.py                          # Compatibility entrypoint forwarding to app.py and src/pipeline.py
├── src/
│   ├── __init__.py                 # Public package exports
│   ├── keypoints.py                # MediaPipe Holistic detection, centering & landmark preview renderer
│   ├── model.py                    # SignBiLSTM network, weight loader & KArSL-100 label loader
│   └── pipeline.py                 # 48-frame padding & thread-safe end-to-end inference pipeline
├── web/
│   ├── index.html                  # Semantic RTL HTML5 dark workstation layout
│   ├── styles.css                  # Flat-pane dark CSS3 theme (IBM Plex Sans Arabic + Mono)
│   ├── app.js                      # Vanilla ES6+ UI controller, drag-and-drop & vocabulary modal
│   └── favicon.png                 # Minimalist app icon
├── tests/
│   ├── test_keypoints.py           # Landmark centering & missing-landmark guard tests
│   ├── test_model.py               # Label count, SignBiLSTM parameter count & probability tests
│   ├── test_pipeline.py            # Sequence padding & end-to-end sample inference tests
│   └── test_web_api.py             # HTTP static asset, health, info & analyze endpoint tests
├── notebooks/
│   ├── KArSL_Dataset_EDA.ipynb     # Frame distribution analysis & f_avg = 48 threshold selection
│   ├── Generate_Keypoint_Arrays.ipynb  # MediaPipe Holistic .npy array generation across 3 signers
│   └── BiLSTM_3_signers_pytorch.ipynb  # PyTorch SignBiLSTM training, evaluation & confusion matrices
├── data/
│   └── KARSL-502_Labels.xlsx       # KArSL-502 gloss table (SignID, Sign-Arabic, Sign-English)
├── models/
│   ├── Holistic_keypoints_BiLSTM_model_3_signers___Date_Time_2026_12_25__16_40_14___Loss_0.04967792769738783___Accuracy_0.98875.pt
│   └── model_3_signers.pt          # Saved PyTorch checkpoints
├── samples/
│   └── skel.mp4                    # Sample Arabic sign video ("هيكل عظمي" / Skeleton)
├── assets/
│   ├── ui_overview.png             # Web Studio prediction & landmark preview screenshot
│   └── ui_vocabulary.png           # Searchable KArSL-100 vocabulary dialog screenshot
├── .gitignore
├── requirements.txt
└── README.md
```
