"""Training pipeline matching the project deck (not run here; untested).
Folder layout: data/<sign_name>/<clip>.mp4 ; static signs also work from single frames.
pip install mediapipe opencv-python tensorflow numpy scikit-learn
"""
import glob, os, numpy as np, cv2, mediapipe as mp
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

SEQ = 16
hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

def vec(frame):
    r = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not r.multi_hand_landmarks: return None
    p = np.array([[l.x, l.y, l.z] for l in r.multi_hand_landmarks[0].landmark])
    p -= p[0]
    return (p / (np.abs(p).max() + 1e-6)).flatten()          # 63-dim normalized vector

def clip_seq(path):
    cap, fr = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok: break
        v = vec(f)
        if v is not None: fr.append(v)
    if len(fr) < 4: return None
    idx = np.linspace(0, len(fr) - 1, SEQ).astype(int)
    return np.array(fr)[idx]                                   # (SEQ, 63)

classes = sorted(os.listdir("data"))
X, y = [], []
for ci, c in enumerate(classes):
    for p in glob.glob(f"data/{c}/*.mp4"):
        s = clip_seq(p)
        if s is not None: X.append(s); y.append(ci)
X, y = np.array(X), np.array(y)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
Xva, Xte, yva, yte = train_test_split(Xte, yte, test_size=0.5, stratify=yte, random_state=0)   # 70/15/15

# Static model: 1D CNN over the 63-d landmark vector (single frame)
cnn = models.Sequential([layers.Input((63, 1)), layers.Conv1D(32, 3, activation="relu"), layers.MaxPool1D(2),
    layers.Conv1D(64, 3, activation="relu"), layers.GlobalAveragePooling1D(), layers.Dense(64, activation="relu"),
    layers.Dropout(0.3), layers.Dense(len(classes), activation="softmax")])
cnn.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
Xf = lambda a: a[:, SEQ // 2, :, None]                          # middle frame
cnn.fit(Xf(Xtr), ytr, validation_data=(Xf(Xva), yva), epochs=40, batch_size=32)
print("CNN test acc:", cnn.evaluate(Xf(Xte), yte)[1])

# Dynamic model: LSTM -> GRU over the 16-frame sequence
rnn = models.Sequential([layers.Input((SEQ, 63)), layers.LSTM(64, return_sequences=True), layers.GRU(64),
    layers.Dropout(0.3), layers.Dense(len(classes), activation="softmax")])
rnn.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
rnn.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=60, batch_size=32)
print("LSTM-GRU test acc:", rnn.evaluate(Xte, yte)[1])
cnn.save("gesturetype_cnn.keras"); rnn.save("gesturetype_lstm_gru.keras")
open("classes.txt", "w").write("\n".join(classes))
