"""MediaPipe Holistic keypoint extraction and landmark preview rendering."""

import base64

import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic
_mp_drawing = mp.solutions.drawing_utils


def mediapipe_detection(image, holistic_model):
    """Run MediaPipe Holistic detection on a BGR frame and return (image, results)."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = holistic_model.process(rgb)
    rgb.flags.writeable = True
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, results


def adjust_landmarks(arr, center):
    """Translate a flat (N * 3,) landmark array relative to a (3,) reference landmark."""
    reshaped = arr.reshape(-1, 3)
    centered = reshaped - np.tile(center, (len(reshaped), 1))
    return centered.reshape(-1)


def extract_keypoints(results):
    """Extract nose/wrist-centered pose (99), left-hand (63), and right-hand (63) vectors."""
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


def render_landmarks_preview(frame, results, max_width=540):
    """Overlay pose and hand skeletons onto a frame and return a base64 JPEG data URI."""
    annotated = frame.copy()
    pose_line = _mp_drawing.DrawingSpec(color=(160, 170, 185), thickness=2, circle_radius=2)
    pose_dot = _mp_drawing.DrawingSpec(color=(240, 244, 248), thickness=2, circle_radius=2)
    hand_line = _mp_drawing.DrawingSpec(color=(129, 185, 16), thickness=2, circle_radius=2)
    hand_dot = _mp_drawing.DrawingSpec(color=(230, 250, 240), thickness=2, circle_radius=2)

    if results.pose_landmarks:
        _mp_drawing.draw_landmarks(annotated, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, pose_dot, pose_line)
    if results.left_hand_landmarks:
        _mp_drawing.draw_landmarks(annotated, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, hand_dot, hand_line)
    if results.right_hand_landmarks:
        _mp_drawing.draw_landmarks(annotated, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, hand_dot, hand_line)

    height, width = annotated.shape[:2]
    if width > max_width:
        scale = max_width / width
        annotated = cv2.resize(annotated, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok:
        return None
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')
