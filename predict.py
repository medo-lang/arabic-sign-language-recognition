import os

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
from torch import nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

mp_holistic = mp.solutions.holistic

_labels_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'KARSL-502_Labels.xlsx')
_karsl_df = pd.read_excel(_labels_path)
words = np.array(_karsl_df[70:170]['Sign-Arabic'].tolist())


def mediapipe_detection(image, model):
    """Run MediaPipe Holistic detection on a BGR frame."""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def adjust_landmarks(arr, center):
    """Center a flat (n*3,) landmark array around a (3,) reference landmark."""
    arr_reshaped = arr.reshape(-1, 3)
    center_repeated = np.tile(center, (len(arr_reshaped), 1))
    return (arr_reshaped - center_repeated).reshape(-1)


def extract_keypoints(results):
    """Extract normalized pose, left-hand, and right-hand keypoints."""
    pose = (
        np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]).flatten()
        if results.pose_landmarks
        else np.zeros(33 * 3)
    )
    lh = (
        np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
        if results.left_hand_landmarks
        else np.zeros(21 * 3)
    )
    rh = (
        np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
        if results.right_hand_landmarks
        else np.zeros(21 * 3)
    )
    return (
        adjust_landmarks(pose, pose[:3]),
        adjust_landmarks(lh, lh[:3]),
        adjust_landmarks(rh, rh[:3]),
    )


class SignBiLSTM(nn.Module):
    """2-layer Bidirectional LSTM classifier for 225-dim Holistic keypoints."""

    def __init__(self, num_classes, input_size=225):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 64, num_layers=2, bidirectional=True, batch_first=True)
        self.fc1 = nn.Linear(128, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        x = torch.cat((h[-2], h[-1]), dim=1)
        return self.fc2(torch.relu(self.fc1(x)))


def predict(model, X):
    """Return softmax class probabilities for input sequences X."""
    model.eval()
    with torch.no_grad():
        batches = torch.tensor(X, dtype=torch.float32).split(32)
        return torch.cat([model(b.to(device)).softmax(1).cpu() for b in batches]).numpy()
