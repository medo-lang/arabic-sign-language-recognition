"""SignBiLSTM architecture, KArSL-100 label loader, and PyTorch inference helpers."""

import os

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LABELS_PATH = os.path.join(ROOT_DIR, 'data', 'KARSL-502_Labels.xlsx')
DEFAULT_WEIGHTS_PATH = os.path.join(
    ROOT_DIR,
    'models',
    'Holistic_keypoints_BiLSTM_model_3_signers___Date_Time_2026_12_25__16_40_14___Loss_0.04967792769738783___Accuracy_0.98875.pt',
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_karsl_labels(labels_path=DEFAULT_LABELS_PATH):
    """Load the 100-class KArSL subset (SignIDs 0071-0170) as (ids, arabic, english)."""
    df = pd.read_excel(labels_path)[70:170]
    return (
        np.array(df['SignID'].tolist()),
        np.array(df['Sign-Arabic'].tolist()),
        np.array(df['Sign-English'].tolist()),
    )


class SignBiLSTM(nn.Module):
    """2-layer Bidirectional LSTM classifier for 225-dimensional Holistic keypoints."""

    def __init__(self, num_classes, input_size=225):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 64, num_layers=2, bidirectional=True, batch_first=True)
        self.fc1 = nn.Linear(128, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        x = torch.cat((h[-2], h[-1]), dim=1)
        return self.fc2(torch.relu(self.fc1(x)))


def load_model(weights_path=DEFAULT_WEIGHTS_PATH, num_classes=100, map_location=device):
    """Instantiate SignBiLSTM, load saved state_dict weights, and set eval mode."""
    net = SignBiLSTM(num_classes).to(map_location)
    state = torch.load(weights_path, map_location=map_location, weights_only=True)
    net.load_state_dict(state)
    net.eval()
    return net


def predict_probabilities(model, sequences, target_device=device):
    """Compute softmax class probabilities for a batch of keypoint sequences."""
    model.eval()
    with torch.no_grad():
        batches = torch.tensor(sequences, dtype=torch.float32).split(32)
        return torch.cat([model(b.to(target_device)).softmax(1).cpu() for b in batches]).numpy()
