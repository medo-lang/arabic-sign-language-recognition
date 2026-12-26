"""End-to-end video sign recognition pipeline."""

import threading
import time

import cv2
import numpy as np

from src.keypoints import (extract_keypoints, mediapipe_detection, mp_holistic,
                           render_landmarks_preview)
from src.model import (DEFAULT_LABELS_PATH, DEFAULT_WEIGHTS_PATH, device,
                       load_karsl_labels, load_model, predict_probabilities)


def pad_sequence(sequence, target_frames=48):
    """Truncate or repeat-last-frame pad a (T, 225) sequence to (target_frames, 225)."""
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2 or len(arr) == 0:
        raise ValueError('Sequence must be a non-empty 2D array')
    if len(arr) >= target_frames:
        return arr[:target_frames]
    pad_count = target_frames - len(arr)
    padding = np.repeat(arr[-1:], pad_count, axis=0)
    return np.concatenate([arr, padding], axis=0)


class SignAnalysisPipeline:
    """Thread-safe inference pipeline combining MediaPipe Holistic and SignBiLSTM."""

    def __init__(self, weights_path=DEFAULT_WEIGHTS_PATH, labels_path=DEFAULT_LABELS_PATH):
        self.sign_ids, self.words, self.english_words = load_karsl_labels(labels_path)
        self.model = load_model(weights_path, num_classes=len(self.words), map_location=device)
        self._lock = threading.Lock()

    def _infer(self, video_path, frames=48, with_preview=False):
        start = time.perf_counter()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError('مقدرتش أقرا الفيديو')

        keypoints = []
        captured = []
        with self._lock:
            try:
                with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
                    while len(keypoints) < frames:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        _, results = mediapipe_detection(frame, holistic)
                        keypoints.append(np.concatenate(extract_keypoints(results)))
                        if with_preview:
                            has_hands = bool(results.left_hand_landmarks or results.right_hand_landmarks)
                            captured.append((frame, results, has_hands))
            finally:
                cap.release()

            if not keypoints:
                raise ValueError('مقدرتش أقرا الفيديو')

            actual_frames = len(keypoints)
            padded = pad_sequence(keypoints, target_frames=frames)
            probs = predict_probabilities(self.model, np.expand_dims(padded, axis=0))[0]

        preview_b64 = None
        if with_preview and captured:
            hand_frames = [item for item in captured if item[2]]
            chosen = hand_frames[len(hand_frames) // 2] if hand_frames else captured[len(captured) // 2]
            preview_b64 = render_landmarks_preview(chosen[0], chosen[1])

        elapsed_ms = round((time.perf_counter() - start) * 1000)
        return probs, elapsed_ms, preview_b64, actual_frames

    def analyze_tuples(self, video_path, frames=48, top_k=3):
        """Return top-k (arabic_word, probability) tuples for one video."""
        probs, _, _, _ = self._infer(video_path, frames=frames, with_preview=False)
        return [(str(self.words[i]), float(probs[i])) for i in probs.argsort()[::-1][:top_k]]

    def analyze_detailed(self, video_path, frames=48, top_k=3, with_preview=True):
        """Return top-k predictions with SignID, bilingual labels, keyframe preview, and timing."""
        probs, elapsed_ms, preview_b64, actual_frames = self._infer(
            video_path, frames=frames, with_preview=with_preview
        )
        preds = [
            {
                'id': int(self.sign_ids[i]),
                'word': str(self.words[i]),
                'english': str(self.english_words[i]),
                'prob': float(probs[i]),
            }
            for i in probs.argsort()[::-1][:top_k]
        ]
        return {
            'predictions': preds,
            'frames': frames,
            'source_frames': actual_frames,
            'device': str(device),
            'elapsed_ms': elapsed_ms,
            'preview_image': preview_b64,
        }


_default_pipeline = None
_init_lock = threading.Lock()


def get_default_pipeline():
    """Lazily initialize and return the shared SignAnalysisPipeline instance."""
    global _default_pipeline
    with _init_lock:
        if _default_pipeline is None:
            _default_pipeline = SignAnalysisPipeline()
    return _default_pipeline


def run_full_analysis(video_path, frames=48, with_preview=True):
    """Run the full 48-frame Holistic + SignBiLSTM analysis on a video file."""
    return get_default_pipeline().analyze_detailed(video_path, frames=frames, with_preview=with_preview)
