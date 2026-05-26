import streamlit as st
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
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title = "IDVS Dashboard",
    page_icon  = "🚗",
    layout     = "wide"
)

# ==============================
# LIGHT THEME CSS
# ==============================
st.markdown("""
<style>
    /* Light background */
    .stApp {
        background: linear-gradient(
            135deg, #f0f4ff 0%,
            #ffffff 50%, #f5f0ff 100%);
    }

    /* Title */
    .idvs-title {
        text-align: center;
        background: linear-gradient(
            90deg, #1a237e, #4a148c,
            #1a237e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 900;
        letter-spacing: 4px;
        padding: 10px 0 0 0;
        text-transform: uppercase;
    }

    .idvs-subtitle {
        text-align: center;
        color: #7986cb;
        font-size: 0.85rem;
        letter-spacing: 6px;
        margin-bottom: 5px;
        font-weight: 600;
    }

    .idvs-badge {
        text-align: center;
        margin-bottom: 20px;
    }

    /* Cards */
    .card {
        background: white;
        border-radius: 16px;
        padding: 20px 15px;
        text-align: center;
        border: 1px solid #e8eaf6;
        box-shadow: 0 2px 12px
            rgba(0,0,0,0.06);
        margin: 6px 0;
        transition: all 0.3s;
    }

    .card:hover {
        box-shadow: 0 6px 20px
            rgba(63,81,181,0.15);
        transform: translateY(-2px);
        border-color: #7986cb;
    }

    .card-label {
        color: #9e9e9e;
        font-size: 0.7rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .card-value {
        font-size: 1.2rem;
        font-weight: 800;
    }

    /* Status colors */
    .status-safe    {color: #2e7d32;}
    .status-danger  {color: #c62828;}
    .status-warning {color: #e65100;}
    .status-info    {color: #1565c0;}
    .status-music   {color: #6a1b9a;}
    .status-neutral {color: #546e7a;}

    /* Alert Banner */
    .alert-banner {
        background: linear-gradient(
            90deg, #ffebee, #ffcdd2);
        border: 2px solid #ef5350;
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        color: #b71c1c;
        font-size: 1.3rem;
        font-weight: 900;
        letter-spacing: 3px;
        margin: 8px 0;
    }

    /* Safe Banner */
    .safe-banner {
        background: linear-gradient(
            90deg, #e8f5e9, #c8e6c9);
        border: 2px solid #66bb6a;
        border-radius: 12px;
        padding: 12px;
        text-align: center;
        color: #1b5e20;
        font-size: 1.1rem;
        font-weight: 800;
        letter-spacing: 2px;
        margin: 8px 0;
    }

    /* Metric boxes */
    .metric-box {
        background: white;
        border-radius: 16px;
        padding: 20px 10px;
        text-align: center;
        border: 1px solid #e8eaf6;
        box-shadow: 0 2px 12px
            rgba(0,0,0,0.05);
        transition: all 0.3s;
    }

    .metric-box:hover {
        box-shadow: 0 6px 20px
            rgba(63,81,181,0.12);
        transform: translateY(-2px);
    }

    .metric-num {
        font-size: 2.2rem;
        font-weight: 900;
        color: #3f51b5;
        line-height: 1.2;
    }

    .metric-lbl {
        font-size: 0.7rem;
        color: #9e9e9e;
        letter-spacing: 2px;
        text-transform: uppercase;
        font-weight: 700;
        margin-top: 5px;
    }

    /* Section headers */
    .section-header {
        color: #3f51b5;
        font-size: 0.85rem;
        font-weight: 800;
        letter-spacing: 3px;
        text-transform: uppercase;
        border-bottom: 2px solid #e8eaf6;
        padding-bottom: 8px;
        margin: 15px 0 12px 0;
    }

    /* EAR Progress */
    .ear-container {
        background: white;
        border-radius: 12px;
        padding: 12px 15px;
        border: 1px solid #e8eaf6;
        box-shadow: 0 2px 8px
            rgba(0,0,0,0.05);
        margin: 6px 0;
    }

    .ear-label {
        color: #9e9e9e;
        font-size: 0.7rem;
        letter-spacing: 2px;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: 6px;
    }

    .ear-value {
        font-size: 1.1rem;
        font-weight: 800;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 12px !important;
        font-weight: 700 !important;
        letter-spacing: 1px !important;
        font-size: 0.85rem !important;
        padding: 10px 5px !important;
        transition: all 0.3s !important;
        border: 2px solid #e8eaf6 !important;
        background: white !important;
        color: #3f51b5 !important;
    }

    .stButton > button:hover {
        border-color: #3f51b5 !important;
        box-shadow: 0 4px 12px
            rgba(63,81,181,0.2) !important;
        transform: translateY(-1px) !important;
    }

    /* Divider */
    hr {
        border-color: #e8eaf6 !important;
        margin: 15px 0 !important;
    }

    /* Camera feed */
    .camera-container {
        background: white;
        border-radius: 16px;
        padding: 10px;
        border: 1px solid #e8eaf6;
        box-shadow: 0 4px 15px
            rgba(0,0,0,0.08);
    }

    /* Score gradient */
    .score-excellent {color: #1b5e20;}
    .score-good      {color: #2e7d32;}
    .score-average   {color: #e65100;}
    .score-poor      {color: #c62828;}

    /* Report card */
    .report-card {
        background: white;
        border-radius: 16px;
        padding: 20px;
        border: 1px solid #e8eaf6;
        box-shadow: 0 4px 15px
            rgba(0,0,0,0.06);
        text-align: center;
    }

    .report-num {
        font-size: 2.5rem;
        font-weight: 900;
        color: #3f51b5;
    }

    .report-lbl {
        font-size: 0.75rem;
        color: #9e9e9e;
        letter-spacing: 2px;
        text-transform: uppercase;
        font-weight: 700;
    }

    /* Hide streamlit default */
    #MainMenu  {visibility: hidden;}
    footer     {visibility: hidden;}
    header     {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==============================
# PYGAME INIT
# ==============================
if not pygame.get_init():
    pygame.init()
    pygame.mixer.init(
        frequency=44100,
        size=-16,
        channels=2,
        buffer=2048
    )

# ==============================
# IMPORTS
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
# MEDIAPIPE EAR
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
# SESSION STATE
# ==============================
defaults = {
    'running'          : False,
    'alert'            : None,
    'music_sys'        : None,
    'music_enabled'    : False,
    'current_emotion'  : 'happy',
    'feat_buffer'      : deque(maxlen=SEQUENCE_LEN),
    'ear_sequence'     : deque(maxlen=10),
    'ear_low_count'    : 0,
    'emotion_counts'   : {
        "angry":0,"happy":0,"sad":0},
    'last_emotion_time': 0.0,
    'history'          : {
        "score"     : [],
        "drowsy"    : [],
        "ear_values": [],
        "timestamps": []
    }
}

for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ==============================
# LOAD MODELS
# ==============================
@st.cache_resource
def load_models():
    cnn  = tf.keras.models.load_model(
        os.path.join(MODEL_PATH,"cnn_best.h5"),
        compile=False)
    lstm = tf.keras.models.load_model(
        os.path.join(MODEL_PATH,"lstm_best.h5"),
        compile=False)
    return cnn, lstm

# ==============================
# EAR FUNCTIONS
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
    return (A+B)/(2.0*C) if C != 0 else 0.3

def get_ear(frame):
    h, w = frame.shape[:2]
    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res  = face_mesh_ear.process(rgb)
    if not res.multi_face_landmarks:
        return 0.3
    lm        = res.multi_face_landmarks[0].landmark
    left_ear  = compute_ear(lm, LEFT_EYE,  w, h)
    right_ear = compute_ear(lm, RIGHT_EYE, w, h)
    return (left_ear + right_ear) / 2.0

# ==============================
# FEATURE EXTRACTION
# ==============================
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
# DROWSINESS
# ==============================
def check_drowsiness(frame, lstm_model):
    # EAR
    ear = get_ear(frame)
    st.session_state.ear_sequence.append(ear)
    avg_ear = np.mean(st.session_state.ear_sequence)

    if avg_ear < EAR_THRESHOLD:
        st.session_state.ear_low_count += 1
    else:
        st.session_state.ear_low_count = max(
            0, st.session_state.ear_low_count - 1)

    ear_drowsy = (st.session_state.ear_low_count
                  >= EAR_CONSEC_FRAMES)

    # LSTM
    feats = extract_features(frame)
    st.session_state.feat_buffer.append(feats)

    lstm_drowsy = False
    lstm_prob   = 0.0

    if len(st.session_state.feat_buffer) >= SEQUENCE_LEN:
        seq  = np.array(
            st.session_state.feat_buffer
        ).reshape(1, SEQUENCE_LEN, -1)
        pred = lstm_model.predict(seq, verbose=0)
        lstm_prob   = float(pred[0][0])
        lstm_drowsy = lstm_prob > 0.4

    drowsy   = ear_drowsy or lstm_drowsy
    ear_prob = max(0.0,
                   min(1.0, 1.0-(avg_ear/0.3)))
    prob     = max(ear_prob, lstm_prob)

    return drowsy, prob, avg_ear

# ==============================
# EMOTION
# ==============================
def detect_emotion(frame, cnn_model):
    now = time.time()
    if (now - st.session_state.last_emotion_time
            < EMOTION_COOLDOWN_SEC):
        return st.session_state.current_emotion, 1.0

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

        counts = st.session_state.emotion_counts
        counts[emotion] += 1
        for e in counts:
            if e != emotion:
                counts[e] = max(0, counts[e]-1)

        if counts[emotion] >= EMOTION_STABLE_FRAMES:
            if (emotion !=
                    st.session_state.current_emotion):
                st.session_state.current_emotion   = emotion
                st.session_state.last_emotion_time = now
                st.session_state.emotion_counts    = {
                    "angry":0,"happy":0,"sad":0}

        return (st.session_state.current_emotion,
                conf)
    except:
        return (st.session_state.current_emotion,
                1.0)

# ==============================
# TITLE
# ==============================
st.markdown(
    '<p class="idvs-title">'
    '🚗 IDVS</p>',
    unsafe_allow_html=True)
st.markdown(
    '<p class="idvs-subtitle">'
    'INTELLIGENT DRIVER VIGILANCE SYSTEM'
    '</p>',
    unsafe_allow_html=True)
st.markdown(
    '<p class="idvs-badge">'
    '<span style="background:#e8eaf6;'
    'color:#3f51b5;padding:4px 12px;'
    'border-radius:20px;font-size:0.75rem;'
    'font-weight:700;letter-spacing:2px">'
    '🧠 AI POWERED &nbsp;·&nbsp; '
    '👁️ REAL-TIME &nbsp;·&nbsp; '
    '🛡️ DRIVER SAFETY'
    '</span></p>',
    unsafe_allow_html=True)

# ==============================
# LOAD MODELS
# ==============================
with st.spinner("🧠 Loading AI Models..."):
    cnn_model, lstm_model = load_models()

col_ok1, col_ok2, col_ok3 = st.columns(3)
col_ok1.success("✅ CNN Emotion Model")
col_ok2.success("✅ LSTM Drowsiness Model")
col_ok3.success("✅ MediaPipe Head Pose")

st.divider()

# ==============================
# CONTROL BUTTONS
# ==============================
b1,b2,b3,b4 = st.columns(4)

with b1:
    start_btn = st.button(
        "▶  START  IDVS",
        use_container_width=True,
        type="primary"
    )
with b2:
    stop_btn = st.button(
        "⏹  STOP  IDVS",
        use_container_width=True
    )
with b3:
    music_label = (
        "🎵  MUSIC  ON"
        if st.session_state.music_enabled
        else "🔇  MUSIC  OFF"
    )
    music_btn = st.button(
        music_label,
        use_container_width=True
    )
with b4:
    reset_btn = st.button(
        "🔄  RESET",
        use_container_width=True
    )

# Music status indicator
if st.session_state.music_enabled:
    st.info(
        "🎵 Music System ON — "
        "Emotions will be scanned & "
        "songs will play based on mood!")
else:
    st.warning(
        "🔇 Music System OFF — "
        "Click MUSIC button to enable "
        "emotion-based music!")

# Button actions
if start_btn:
    st.session_state.running    = True
    st.session_state.alert      = AlertManager()
    st.session_state.music_sys  = \
        types.SimpleNamespace(
            play_music=play_music,
            stop_music=stop_music
        )
    st.session_state.history    = {
        "score"     : [],
        "drowsy"    : [],
        "ear_values": [],
        "timestamps": []
    }
    st.session_state.ear_low_count = 0
    st.session_state.ear_sequence  = deque(
        maxlen=10)
    st.session_state.feat_buffer   = deque(
        maxlen=SEQUENCE_LEN)

if stop_btn:
    st.session_state.running = False
    stop_music()

if music_btn:
    st.session_state.music_enabled = \
        not st.session_state.music_enabled
    if not st.session_state.music_enabled:
        stop_music()
    st.rerun()

if reset_btn:
    for k, v in defaults.items():
        st.session_state[k] = v
    stop_music()
    st.rerun()

st.divider()

# ==============================
# MAIN LAYOUT
# ==============================
cam_col, status_col = st.columns([3, 2])

with cam_col:
    st.markdown(
        '<p class="section-header">'
        '📷 Live Camera Feed</p>',
        unsafe_allow_html=True)
    frame_ph  = st.empty()
    alert_ph  = st.empty()

with status_col:
    st.markdown(
        '<p class="section-header">'
        '📊 Real-Time Status</p>',
        unsafe_allow_html=True)
    status_ph  = st.empty()
    drowsy_ph  = st.empty()
    ear_ph     = st.empty()
    emotion_ph = st.empty()
    gaze_ph    = st.empty()
    music_ph   = st.empty()
    score_ph   = st.empty()

st.divider()

# Session Stats
st.markdown(
    '<p class="section-header">'
    '📈 Session Statistics</p>',
    unsafe_allow_html=True)

mc1,mc2,mc3,mc4,mc5 = st.columns(5)
m_drowsy  = mc1.empty()
m_dist    = mc2.empty()
m_angry   = mc3.empty()
m_sad     = mc4.empty()
m_score   = mc5.empty()

st.divider()

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown(
        '<p class="section-header">'
        '📉 Drive Score History</p>',
        unsafe_allow_html=True)
    score_chart = st.empty()

with chart_col2:
    st.markdown(
        '<p class="section-header">'
        '👁️ EAR Value History</p>',
        unsafe_allow_html=True)
    ear_chart = st.empty()

# ==============================
# HELPER FUNCTIONS
# ==============================
def render_card(ph, label, value, css):
    ph.markdown(
        f'<div class="card">'
        f'<div class="card-label">{label}</div>'
        f'<div class="card-value {css}">'
        f'{value}</div></div>',
        unsafe_allow_html=True)

def render_metric(ph, emoji, label, value,
                  color="#3f51b5"):
    ph.markdown(
        f'<div class="metric-box">'
        f'<div class="metric-num" '
        f'style="color:{color}">'
        f'{emoji} {value}</div>'
        f'<div class="metric-lbl">'
        f'{label}</div></div>',
        unsafe_allow_html=True)

def render_ear(ph, avg_ear):
    if avg_ear > 0.28:
        color = "#2e7d32"
        label = "Eyes Open ✅"
    elif avg_ear > 0.22:
        color = "#e65100"
        label = "Eyes Heavy ⚠️"
    else:
        color = "#c62828"
        label = "Eyes Closed 😴"

    pct = min(avg_ear / 0.4, 1.0) * 100

    ph.markdown(
        f'<div class="ear-container">'
        f'<div class="ear-label">EAR — Eye Aspect Ratio</div>'
        f'<div class="ear-value" '
        f'style="color:{color}">'
        f'{label} &nbsp; {avg_ear:.3f}</div>'
        f'<div style="background:#f5f5f5;'
        f'border-radius:8px;height:10px;'
        f'margin-top:8px;overflow:hidden">'
        f'<div style="background:{color};'
        f'width:{pct:.0f}%;height:100%;'
        f'border-radius:8px;'
        f'transition:width 0.3s"></div>'
        f'</div></div>',
        unsafe_allow_html=True)

# Default cards
if not st.session_state.running:
    frame_ph.info(
        "👆 Click **START IDVS** to begin "
        "driver monitoring!")
    render_card(status_ph,
                "System Status",
                "⏸️ Standby",
                "status-neutral")
    render_card(drowsy_ph,
                "Drowsiness",
                "— —",
                "status-neutral")
    render_ear(ear_ph, 0.30)
    render_card(emotion_ph,
                "Emotion",
                "— —",
                "status-neutral")
    render_card(gaze_ph,
                "Gaze Direction",
                "— —",
                "status-neutral")
    render_card(music_ph,
                "Music System",
                "🔇 OFF",
                "status-neutral")
    render_card(score_ph,
                "Drive Score",
                "100 / 100",
                "status-safe")

    render_metric(m_drowsy,"😴","Drowsy","0")
    render_metric(m_dist,  "📱","Distracted","0")
    render_metric(m_angry, "😠","Angry","0")
    render_metric(m_sad,   "😢","Sad","0")
    render_metric(m_score, "🏆","Score","100",
                  "#2e7d32")

# ==============================
# MAIN LOOP
# ==============================
if st.session_state.running:
    cap         = cv2.VideoCapture(0)
    frame_count = 0
    dist_dur    = 0.0
    emotion     = "happy"
    conf        = 1.0
    drowsy      = False
    prob        = 0.0
    avg_ear     = 0.3
    direction   = "FORWARD"
    alert_lvl   = 0

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # 1 — HEAD POSE
        direction, _, _, _, _ = \
            get_head_pose(frame)
        if direction == "NO_FACE":
            direction = "FORWARD"

        # 2 — DROWSINESS
        drowsy, prob, avg_ear = \
            check_drowsiness(frame, lstm_model)

        # 3 — EMOTION
        if (frame_count % 5 == 0 and
                st.session_state.music_enabled):
            emotion, conf = detect_emotion(
                frame, cnn_model)

        # 4 — SONG EVENTS
        if st.session_state.music_enabled:
            for event in pygame.event.get():
                if event.type == pygame.USEREVENT:
                    play_music(emotion)

        # 5 — ALERTS
        alert     = st.session_state.alert
        music_sys = st.session_state.music_sys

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
                if st.session_state.music_enabled:
                    alert.check_emotion(
                        emotion, music_sys)

        # 6 — HISTORY
        stats = alert.get_session_stats()
        hist  = st.session_state.history
        hist["score"].append(stats["score"])
        hist["drowsy"].append(1 if drowsy else 0)
        hist["ear_values"].append(
            round(avg_ear, 3))
        hist["timestamps"].append(
            time.strftime("%H:%M:%S"))

        # 7 — FRAME OVERLAY
        h_f, w_f = frame.shape[:2]
        overlay  = frame.copy()
        cv2.rectangle(overlay,
                      (0,0),(w_f,50),
                      (255,255,255),-1)
        cv2.addWeighted(overlay,0.85,
                        frame,0.15,0,frame)

        dc = (50,150,50) if not drowsy \
             else (0,0,200)
        cv2.putText(frame,
                    "ALERT" if not drowsy
                    else "DROWSY!",
                    (10,35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, dc, 2)

        gc = (50,150,50) \
            if direction == "FORWARD" \
            else (0,0,200)
        cv2.putText(frame, direction,
                    (w_f-160,35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, gc, 2)

        if st.session_state.music_enabled:
            ec = {"angry":(0,0,200),
                  "happy":(50,150,50),
                  "sad"  :(200,100,0)}
            cv2.putText(frame,
                        emotion.upper(),
                        (w_f//2-50,35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        ec.get(emotion,
                               (100,100,100)),2)

        # EAR bar on frame
        ear_w = int(150 * min(avg_ear/0.4, 1.0))
        ear_c = ((50,150,50) if avg_ear > 0.28
                 else (0,140,255) if avg_ear > 0.22
                 else (0,0,200))
        cv2.rectangle(frame,
                      (10,h_f-30),
                      (160,h_f-15),
                      (220,220,220),-1)
        cv2.rectangle(frame,
                      (10,h_f-30),
                      (10+ear_w,h_f-15),
                      ear_c,-1)
        cv2.putText(frame,
                    f"EAR:{avg_ear:.2f}",
                    (165,h_f-16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,(80,80,80),1)

        if alert_lvl > 0:
            ac = {1:(0,100,255),
                  2:(0,50,200),
                  3:(0,0,200)}
            cv2.rectangle(frame,
                          (w_f//2-170,h_f//2-40),
                          (w_f//2+170,h_f//2+10),
                          (255,235,235),-1)
            cv2.rectangle(frame,
                          (w_f//2-170,h_f//2-40),
                          (w_f//2+170,h_f//2+10),
                          ac.get(alert_lvl,
                                 (0,0,200)),2)
            cv2.putText(frame,
                        f"ALERT LEVEL {alert_lvl}!",
                        (w_f//2-150,h_f//2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        ac.get(alert_lvl,
                               (0,0,200)),3)

        if dist_dur > 0:
            progress = min(dist_dur/2.0, 1.0)
            bar_w    = int((w_f-20)*progress)
            cv2.rectangle(frame,
                          (10,h_f-55),
                          (w_f-10,h_f-40),
                          (220,220,220),-1)
            cv2.rectangle(frame,
                          (10,h_f-55),
                          (10+bar_w,h_f-40),
                          (0,0,200),-1)
            cv2.putText(frame,
                        f"Distracted: {dist_dur:.1f}s",
                        (15,h_f-42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,(80,80,80),1)

        # Show frame
        rgb = cv2.cvtColor(frame,
                            cv2.COLOR_BGR2RGB)
        frame_ph.image(rgb,
                       channels="RGB",
                       use_container_width=True)

        # Alert banner
        if alert_lvl > 0:
            alert_ph.markdown(
                f'<div class="alert-banner">'
                f'🚨 DROWSINESS ALERT'
                f' LEVEL {alert_lvl} 🚨'
                f'</div>',
                unsafe_allow_html=True)
        elif drowsy:
            alert_ph.markdown(
                '<div class="alert-banner">'
                '😴 DRIVER IS DROWSY!'
                '</div>',
                unsafe_allow_html=True)
        else:
            safe = direction == "FORWARD"
            if safe:
                alert_ph.markdown(
                    '<div class="safe-banner">'
                    '✅ DRIVING SAFELY'
                    '</div>',
                    unsafe_allow_html=True)
            else:
                alert_ph.markdown(
                    '<div class="alert-banner">'
                    f'⚠️ DISTRACTED — {direction}'
                    '</div>',
                    unsafe_allow_html=True)

        # STATUS CARDS
        safe_overall = (not drowsy and
                        direction == "FORWARD")
        render_card(
            status_ph,
            "System Status",
            "✅ SAFE DRIVING" if safe_overall
            else "⚠️ ATTENTION NEEDED",
            "status-safe" if safe_overall
            else "status-danger")

        render_card(
            drowsy_ph,
            "Drowsiness",
            f"{'😴 DROWSY!' if drowsy else '✅ ALERT'}"
            f"  {prob:.0%}",
            "status-danger" if drowsy
            else "status-safe")

        render_ear(ear_ph, avg_ear)

        if st.session_state.music_enabled:
            ec2 = {"angry":"status-danger",
                   "happy":"status-safe",
                   "sad"  :"status-warning"}
            emo_icons = {
                "angry":"😠",
                "happy":"😊",
                "sad"  :"😢"}
            render_card(
                emotion_ph,
                "Emotion",
                f"{emo_icons.get(emotion,'')}"
                f" {emotion.upper()}"
                f"  {conf:.0%}",
                ec2.get(emotion,"status-info"))
        else:
            render_card(
                emotion_ph,
                "Emotion",
                "🔇 Enable Music",
                "status-neutral")

        gc2 = ("status-danger"
               if direction != "FORWARD"
               else "status-safe")
        dir_icons = {
            "FORWARD":"✅",
            "LEFT"   :"⬅️",
            "RIGHT"  :"➡️",
            "UP"     :"⬆️",
            "DOWN"   :"⬇️"
        }
        render_card(
            gaze_ph,
            "Gaze Direction",
            f"{dir_icons.get(direction,'')}"
            f" {direction}",
            gc2)

        if st.session_state.music_enabled:
            song = get_current_song()
            render_card(
                music_ph,
                "Now Playing",
                f"🎵 {song if song else 'Loading...'}",
                "status-music")
        else:
            render_card(
                music_ph,
                "Music System",
                "🔇 Click Music Button",
                "status-neutral")

        s_score = stats["score"]
        s_cls   = (
            "status-safe"    if s_score >= 75
            else "status-warning"
            if s_score >= 50
            else "status-danger")
        render_card(
            score_ph,
            "Drive Score",
            f"🏆 {s_score}/100"
            f" — {stats['grade']}",
            s_cls)

        # METRICS
        render_metric(
            m_drowsy,"😴","Drowsy Events",
            stats["drowsy"],
            "#c62828" if stats["drowsy"]>0
            else "#2e7d32")
        render_metric(
            m_dist,"📱","Distractions",
            stats["distracted"],
            "#e65100" if stats["distracted"]>0
            else "#2e7d32")
        render_metric(
            m_angry,"😠","Angry",
            stats["angry"],
            "#c62828" if stats["angry"]>0
            else "#2e7d32")
        render_metric(
            m_sad,"😢","Sad",
            stats["sad"],
            "#1565c0" if stats["sad"]>0
            else "#2e7d32")
        render_metric(
            m_score,"🏆","Score",
            f"{s_score}",
            "#2e7d32" if s_score>=75
            else "#e65100" if s_score>=50
            else "#c62828")

        # CHARTS
        if len(hist["score"]) > 2:
            score_chart.line_chart(
                {"Drive Score":
                 hist["score"][-60:]})

        if len(hist["ear_values"]) > 2:
            ear_chart.line_chart(
                {"EAR Value":
                 hist["ear_values"][-60:]})

        time.sleep(0.03)

    cap.release()
    stop_music()

# ==============================
# FINAL REPORT
# ==============================
if (st.session_state.alert is not None and
        not st.session_state.running):
    stats = st.session_state.alert\
        .get_session_stats()

    st.divider()
    st.markdown(
        '<p class="section-header">'
        '🏁 Final Session Report</p>',
        unsafe_allow_html=True)

    r1,r2,r3,r4,r5 = st.columns(5)

    for col, emoji, label, val in [
        (r1,"⏱️","Drive Time",
         stats["duration"]),
        (r2,"😴","Drowsy Events",
         str(stats["drowsy"])),
        (r3,"📱","Distractions",
         str(stats["distracted"])),
        (r4,"🏆","Final Score",
         f"{stats['score']}/100"),
        (r5,"⭐","Grade",
         stats["grade"])
    ]:
        col.markdown(
            f'<div class="report-card">'
            f'<div class="report-num">'
            f'{emoji}</div>'
            f'<div class="report-num" '
            f'style="font-size:1.5rem">'
            f'{val}</div>'
            f'<div class="report-lbl">'
            f'{label}</div>'
            f'</div>',
            unsafe_allow_html=True)