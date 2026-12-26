import os
import threading
import tkinter as tk
from tkinter import filedialog

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch

# predict.py must be in the same folder
from predict import (SignBiLSTM, device, extract_keypoints, mediapipe_detection,
                     mp_holistic, predict, words)

model = SignBiLSTM(len(words)).to(device)
model.load_state_dict(torch.load('Holistic_keypoints_BiLSTM_model_3_signers___Date_Time_2026_12_25__16_40_14___Loss_0.04967792769738783___Accuracy_0.98875.pt', map_location=device, weights_only=True))


def analyze(path, frames=48):
    """Returns the top 3 (word, probability) for one video."""
    video = cv2.VideoCapture(path)
    keypoints = []
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while len(keypoints) < frames:
            ok, frame = video.read()
            if not ok:
                break
            _, results = mediapipe_detection(frame, holistic)
            keypoints.append(np.concatenate(extract_keypoints(results)))
    video.release()
    if not keypoints:
        raise ValueError('مقدرتش أقرا الفيديو')
    keypoints += [keypoints[-1]] * (frames - len(keypoints))  # same padding as training
    probs = predict(model, np.array([keypoints]))[0]
    return [(words[i], float(probs[i])) for i in probs.argsort()[::-1][:3]]


def main():
    root = tk.Tk()
    root.title('Arabic Sign Language Recognition')
    root.geometry('520x360')

    def show(text):
        button.config(state='normal')
        result.config(text=text)

    def work(path):
        try:
            top = analyze(path)
            (word, p), others = top[0], top[1:]
            text = f'{word}\n{p:.0%}\n\n' + '\n'.join(f'{w}  ({q:.0%})' for w, q in others)
        except Exception as e:
            text = f'Error: {e}'
        root.after(0, show, text)

    def choose():
        path = filedialog.askopenfilename(filetypes=[('Video', '*.mp4 *.avi *.mov *.mkv')])
        if path:
            button.config(state='disabled')
            result.config(text='جاري التحليل...')
            threading.Thread(target=work, args=(path,), daemon=True).start()

    button = tk.Button(root, text='اختار فيديو', font=('Segoe UI', 16), command=choose)
    button.pack(pady=25)
    result = tk.Label(root, font=('Segoe UI', 18), justify='center')
    result.pack()
    root.mainloop()


if __name__ == '__main__':
    main()