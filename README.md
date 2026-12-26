# Arabic Sign Language Recognition (BiLSTM + MediaPipe Holistic)

A PyTorch-based Arabic Sign Language (ArSL) recognition project trained on 100 sign classes from the **KArSL** dataset across 3 signers using **MediaPipe Holistic** keypoints and a stacked **Bidirectional LSTM (`SignBiLSTM`)** model, along with a **Tkinter** desktop GUI for video inference.

## Overview

- **Dataset:** KArSL subset (`KARSL-502_Labels.xlsx`, rows `70:170` / SignIDs `0071`–`0170`, 100 Arabic sign classes) across 3 signers (`1`, `2`, `3`)
- **Sequence Length:** `48` frames per video (`f_avg = 48`)
- **Features per Frame (`225`):**
  - Pose landmarks: `33 × 3 = 99` (centered relative to the nose)
  - Left hand landmarks: `21 × 3 = 63` (centered relative to the left wrist)
  - Right hand landmarks: `21 × 3 = 63` (centered relative to the right wrist)
- **Dataset Splits:**
  - Train: `10,173` sequences `(10173, 48, 225)`
  - Validation: `2,544` sequences `(2544, 48, 225)` (20% split from train, `random_state=42`)
  - Test: `2,400` sequences `(2400, 48, 225)`

## Model Architecture & Results

`SignBiLSTM` (`255,748` trainable parameters):

1. 2-layer stacked Bidirectional LSTM (`input_size=225`, `hidden_size=64` per direction → `128` features)
2. Fully connected layer `Linear(128, 32)` + `ReLU`
3. Output layer `Linear(32, 100)` (logits with `CrossEntropyLoss`)

**Recorded Evaluation (`BiLSTM_3_signers_pytorch.ipynb`):**
- **Train:** Loss `0.0031`, Accuracy `99.92%`
- **Test:** Loss `0.0497`, Accuracy `98.875%`

## Repository Structure

| File | Description |
| --- | --- |
| `KArSL_Dataset_EDA.ipynb` | Exploratory data analysis on the 100-class KArSL subset and frame-count analysis (`f_avg = 48`). |
| `Generate_Keypoint_Arrays.ipynb` | Extracts pose, left-hand, and right-hand `.npy` keypoint arrays from dataset videos using MediaPipe Holistic. |
| `BiLSTM_3_signers_pytorch.ipynb` | Loads keypoint arrays, trains and evaluates `SignBiLSTM` in PyTorch, plots loss/accuracy & confusion matrices, and exports weights. |
| `gui.py` | Tkinter GUI to select a video (`.mp4`, `.avi`, `.mov`, `.mkv`) and display the top 3 predicted Arabic signs with confidence scores. |
| `KARSL-502_Labels.xlsx` | KArSL-502 gloss labels (`SignID`, `Sign-Arabic`, `Sign-English`). |
| `Holistic_keypoints_BiLSTM_model_3_signers___Date_Time_2026_12_25__16_40_14___Loss_0.04967792769738783___Accuracy_0.98875.pt` | Saved `SignBiLSTM` `state_dict` checkpoint (`98.875%` test accuracy). |
| `model_3_signers.pt` | Saved PyTorch model file for the 3-signer model. |
| `skel.mp4` | Sample sign video. |

## Requirements

Core libraries used across the notebooks and GUI:

- Python 3.x
- `torch`
- `mediapipe`
- `opencv-python` (`cv2`)
- `numpy`
- `pandas`
- `openpyxl` (for reading `KARSL-502_Labels.xlsx`)
- `scikit-learn`
- `matplotlib`, `seaborn`, `tqdm`, `h5py`

Install dependencies:

```bash
pip install torch mediapipe opencv-python numpy pandas openpyxl scikit-learn matplotlib seaborn tqdm h5py
```

## Usage

### 1. Notebooks Pipeline
1. Run **`KArSL_Dataset_EDA.ipynb`** to inspect the KArSL label subset and frame distribution.
2. Run **`Generate_Keypoint_Arrays.ipynb`** to extract `pose_keypoints`, `lh_keypoints`, and `rh_keypoints` `.npy` files from the signer video folders.
3. Run **`BiLSTM_3_signers_pytorch.ipynb`** to train, evaluate, and save `SignBiLSTM` checkpoints (update `base_path` to point to your local dataset directory).

### 2. Desktop GUI (`gui.py`)
```bash
python gui.py
```

> **Note:** `gui.py` imports `SignBiLSTM`, `device`, `extract_keypoints`, `mediapipe_detection`, `mp_holistic`, `predict`, and `words` from a companion `predict.py` module in the same folder. Make sure `predict.py` is present in the directory alongside `gui.py` and the `.pt` checkpoint before running the GUI.
