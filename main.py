import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pygame
import time
import os
import sys
import types
import warnings
warnings.filterwarnings('ignore')

from collections import deque
from skimage.feature import hog
from scipy.spatial import distance

# ==============================
# PATHS
# ==============================
BASE_PATH  = r"C:\Users\X280\OneDrive\Desktop\IDVS"
MODEL_PATH = os.path.join(BASE_PATH, "models")
sys.path.append(BASE_PATH)
sys.path.append(os.path.join(BASE_PATH, "src"))

# ==============================
# PYGAME INIT
# ==============================
pygame.init()
pygame.mixer.init(
    frequency=44100,
    size=-16,
    channels=2,
    buffer=2048
)

# ==============================
# MODULES
# ==============================
from music_system_module  import (
    play_music, stop_music,
    get_current_song)
from alert_manager_module import AlertManager
from head_pose_module     import (
    get_head_pose, is_distracted)

# ==============================
# CONSTANTS
# ==============================
EMOTIONS              = ['angry','happy','sad']
IMG_SIZE              = 48
SEQUENCE_LEN          = 20
EMOTION_STABLE_FRAMES = 8
EMOTION_COOLDOWN_SEC  = 10
EAR_THRESHOLD         = 0.22
EAR_CONSEC_FRAMES     = 3

# ==============================
# MEDIAPIPE — EAR
# ==============================
mp_face_mesh  = mp.solutions.face_mesh
face_mesh_ear = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ==============================
# LOAD MODELS
# ==============================
print("\n" + "="*45)
print("  Loading IDVS Models...")
print("="*45)

cnn_model = tf.keras.models.load_model(
    os.path.join(MODEL_PATH,"cnn_best.h5"),
    compile=False)
print("  CNN Emotion Model    : Loaded!")

lstm_model = tf.keras.models.load_model(
    os.path.join(MODEL_PATH,"lstm_best.h5"),
    compile=False)
print("  LSTM Drowsiness Model: Loaded!")
print("="*45 + "\n")

# ==============================
# EAR CALCULATION
# ==============================
def compute_ear(landmarks, indices, w, h):
    pts = []
    for idx in indices:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        pts.append((x, y))
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C) if C != 0 else 0.3

def get_ear(frame):
    h, w = frame.shape[:2]
    rgb  = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB)
    res  = face_mesh_ear.process(rgb)
    if not res.multi_face_landmarks:
        return 0.3
    lm        = res.multi_face_landmarks[0].landmark
    left_ear  = compute_ear(lm, LEFT_EYE,  w, h)
    right_ear = compute_ear(lm, RIGHT_EYE, w, h)
    return (left_ear + right_ear) / 2.0

# ==============================
# FEATURE EXTRACTION — LSTM
# ==============================
feat_buffer  = deque(maxlen=SEQUENCE_LEN)
ear_sequence = deque(maxlen=10)

def extract_features(frame):
    gray      = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY)
    resized   = cv2.resize(gray,(48,48))
    norm      = resized / 255.0
    hog_feat  = hog(norm,
                    orientations=8,
                    pixels_per_cell=(8,8),
                    cells_per_block=(2,2),
                    visualize=False)
    mean_val  = norm.mean()
    std_val   = norm.std()
    top_half  = norm[:24,:].mean()
    bot_half  = norm[24:,:].mean()
    ratio     = top_half / (bot_half + 1e-5)
    sharpness = cv2.Laplacian(
        resized, cv2.CV_64F).var() / 10000.0
    return np.concatenate([
        hog_feat,
        [mean_val, std_val, ratio, sharpness]
    ])

# ==============================
# DROWSINESS — EAR + LSTM
# ==============================
ear_low_count = 0

def check_drowsiness(frame):
    global ear_low_count

    # Method 1 — EAR (Primary!)
    ear = get_ear(frame)
    ear_sequence.append(ear)
    avg_ear = np.mean(ear_sequence)

    # Consecutive frames check
    if avg_ear < EAR_THRESHOLD:
        ear_low_count += 1
    else:
        ear_low_count = max(0, ear_low_count - 1)

    ear_drowsy = ear_low_count >= EAR_CONSEC_FRAMES

    # Method 2 — LSTM (Secondary)
    feats = extract_features(frame)
    feat_buffer.append(feats)

    lstm_drowsy = False
    lstm_prob   = 0.0

    if len(feat_buffer) >= SEQUENCE_LEN:
        seq  = np.array(feat_buffer).reshape(
            1, SEQUENCE_LEN, -1)
        pred = lstm_model.predict(
            seq, verbose=0)
        lstm_prob   = float(pred[0][0])
        lstm_drowsy = lstm_prob > 0.4

    # Combined result
    drowsy = ear_drowsy or lstm_drowsy

    # Probability
    ear_prob  = max(0.0, min(1.0,
        1.0 - (avg_ear / 0.3)))
    prob      = max(ear_prob, lstm_prob)

    return drowsy, prob, avg_ear

# ==============================
# EMOTION DETECTION
# ==============================
emotion_counts    = {
    "angry":0,"happy":0,"sad":0}
current_emotion   = "happy"
last_emotion_time = 0.0

def detect_emotion(frame):
    global current_emotion
    global last_emotion_time
    global emotion_counts

    now = time.time()
    if (now - last_emotion_time) >= EMOTION_COOLDOWN_SEC:
        return current_emotion, 1.0

    try:
        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY)
        res  = cv2.resize(
            gray,(IMG_SIZE,IMG_SIZE))
        norm = res / 255.0
        inp  = norm.reshape(
            1,IMG_SIZE,IMG_SIZE,1)

        pred    = cnn_model.predict(
            inp, verbose=0)
        emotion = EMOTIONS[np.argmax(pred)]
        conf    = float(np.max(pred))

        emotion_counts[emotion] += 1
        for e in emotion_counts:
            if e != emotion:
                emotion_counts[e] = max(
                    0, emotion_counts[e]-1)

        if (emotion_counts[emotion] >=
                EMOTION_STABLE_FRAMES):
            if emotion != current_emotion:
                print(f"Emotion: "
                      f"{current_emotion}"
                      f" → {emotion}")
                current_emotion   = emotion
                last_emotion_time = now
                emotion_counts    = {
                    "angry":0,
                    "happy":0,
                    "sad"  :0
                }

        return current_emotion, conf
    except:
        return current_emotion, 1.0

# ==============================
# DRAW HUD
# ==============================
def draw_hud(frame, emotion, conf,
             drowsy, prob, avg_ear,
             direction, alert_lvl,
             dist_dur, song, stats,
             music_enabled):

    h, w    = frame.shape[:2]
    overlay = frame.copy()

    cv2.rectangle(overlay,
                  (0,0),(w,165),
                  (0,0,0),-1)
    cv2.addWeighted(overlay,0.6,
                    frame,0.4,0,frame)

    # Title
    cv2.putText(frame,
                "IDVS - Driver Vigilance System",
                (10,25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,(255,215,0),2)

    # Drowsy
    dc = (0,0,255) if drowsy else (0,220,100)
    cv2.putText(frame,
                f"Drowsy : "
                f"{'DROWSY!' if drowsy else 'ALERT'}"
                f"  {prob:.0%}"
                f"  EAR:{avg_ear:.2f}",
                (10,58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, dc, 2)

    # EAR bar
    ear_bar_w = int(200 * min(avg_ear/0.4, 1.0))
    ear_color = ((0,220,100) if avg_ear > 0.25
                 else (0,165,255) if avg_ear > 0.22
                 else (0,0,255))
    cv2.rectangle(frame,
                  (10,65),(210,75),
                  (50,50,50),-1)
    cv2.rectangle(frame,
                  (10,65),
                  (10+ear_bar_w,75),
                  ear_color,-1)
    cv2.putText(frame,"EAR",
                (215,75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,(200,200,200),1)

    # Emotion
    ec = {"angry":(0,0,255),
          "happy":(0,220,100),
          "sad"  :(0,140,255)}
    if music_enabled:
        cv2.putText(frame,
                    f"Emotion: {emotion.upper()}"
                    f"  {conf:.0%}",
                    (10,100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    ec.get(emotion,
                           (255,255,255)),2)
    else:
        cv2.putText(frame,
                    "Emotion: Press M for Music",
                    (10,100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,(100,100,100),2)

    # Gaze
    gc = ((0,0,255)
          if direction != "FORWARD"
          else (0,220,100))
    cv2.putText(frame,
                f"Gaze   : {direction}",
                (10,132),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, gc, 2)

    # Score + Music
    cv2.putText(frame,
                f"Score: {stats['score']}/100",
                (w-170,28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,(255,215,0),2)

    music_txt = ("MUSIC ON" if music_enabled
                 else "MUSIC OFF")
    music_col = ((170,0,255) if music_enabled
                 else (100,100,100))
    cv2.putText(frame, music_txt,
                (w-130,58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, music_col, 1)

    # Alert level
    if alert_lvl > 0:
        ac = {1:(0,140,255),
              2:(0,50,255),
              3:(0,0,255)}
        cv2.rectangle(frame,
                      (w//2-180,h//2-45),
                      (w//2+180,h//2+15),
                      (0,0,0),-1)
        cv2.rectangle(frame,
                      (w//2-180,h//2-45),
                      (w//2+180,h//2+15),
                      ac.get(alert_lvl,
                             (0,0,255)),2)
        cv2.putText(frame,
                    f"! ALERT LEVEL {alert_lvl} !",
                    (w//2-160,h//2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    ac.get(alert_lvl,
                           (0,0,255)),3)

    # Distraction bar
    if dist_dur > 0:
        progress = min(dist_dur/2.0, 1.0)
        bar_w    = int((w-20)*progress)
        cv2.rectangle(frame,
                      (10,h-25),
                      (w-10,h-10),
                      (50,50,50),-1)
        cv2.rectangle(frame,
                      (10,h-25),
                      (10+bar_w,h-10),
                      (0,0,255),-1)
        cv2.putText(frame,
                    f"Distracted: {dist_dur:.1f}s",
                    (15,h-12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,(255,255,255),1)

    # Song
    if song and music_enabled:
        cv2.rectangle(frame,
                      (0,h-35),(w,h),
                      (0,0,0),-1)
        cv2.putText(frame,
                    f"Music: {song}",
                    (10,h-12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,(200,200,200),1)

    return frame

# ==============================
# MUSIC NAMESPACE
# ==============================
music_sys = types.SimpleNamespace(
    play_music=play_music,
    stop_music=stop_music
)

# ==============================
# MAIN
# ==============================
def main():
    cap           = cv2.VideoCapture(0)
    alert         = AlertManager()
    music_enabled = False

    print("="*45)
    print("  IDVS Started!")
    print("  M = Toggle Music ON/OFF")
    print("  Q = Quit + Session Report")
    print("="*45 + "\n")

    frame_count = 0
    dist_dur    = 0.0
    emotion     = "happy"
    conf        = 1.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # 1 — HEAD POSE
        direction, _, _, _, _ = \
            get_head_pose(frame)
        if direction == "NO_FACE":
            direction = "FORWARD"

        # 2 — DROWSINESS (EAR + LSTM)
        drowsy, prob, avg_ear = \
            check_drowsiness(frame)

        # 3 — EMOTION
        if (frame_count % 5 == 0 and
                music_enabled):
            emotion, conf = detect_emotion(frame)

        # 4 — SONG EVENTS
        if music_enabled:
            for event in pygame.event.get():
                if event.type == pygame.USEREVENT:
                    print("Song ended → Next!")
                    play_music(emotion)

        # 5 — ALERTS
        alert_lvl = alert.check_drowsiness(
            drowsy, music_sys)

        dist_dur = 0.0
        if not drowsy:
            distracted = is_distracted(direction)
            if distracted:
                _, dist_dur = \
                    alert.check_distraction(True)
            else:
                alert.check_distraction(False)
                if music_enabled:
                    alert.check_emotion(
                        emotion, music_sys)

        # 6 — HUD
        stats = alert.get_session_stats()
        frame = draw_hud(
            frame, emotion, conf,
            drowsy, prob, avg_ear,
            direction, alert_lvl,
            dist_dur,
            get_current_song(),
            stats, music_enabled
        )

        cv2.imshow("IDVS", frame)

        # Keys
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('m'):
            music_enabled = not music_enabled
            if not music_enabled:
                stop_music()
                print("Music OFF!")
            else:
                print("Music ON!")

    alert.print_session_report()
    cap.release()
    cv2.destroyAllWindows()
    stop_music()
    pygame.mixer.quit()
    print("\nIDVS Stopped!")


if __name__ == "__main__":
    main()