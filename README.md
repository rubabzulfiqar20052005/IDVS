# IDVS — Intelligent Driver Vigilance System

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.13-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

##  Overview
Real-time AI-powered driver monitoring system
that detects drowsiness, emotions, and 
distractions using Deep Learning & Computer Vision.

##  Features
| Feature | Technology | Accuracy |
|---------|-----------|----------|
| 😴 Drowsiness Detection | LSTM + EAR | ~100% |
| 😊 Emotion Detection | CNN | ~84% |
| 📱 Distraction Detection | MediaPipe | Real-time |
| 🎵 Smart Music System | Pygame | Emotion-based |
| 🔊 Voice Alerts | pyttsx3 | 3 Alert Levels |
| 📊 Live Dashboard | Streamlit | Real-time |

## Models Used
- **Bidirectional LSTM** → Drowsiness via eye sequence
- **Deep CNN** → Emotion classification (Angry/Happy/Sad)
- **MediaPipe Face Mesh** → Head pose & distraction

## Project Structure

IDVS/
├── src/
│   ├── alert_manager_module.py
│   ├── head_pose_module.py
│   └── music_system_module.py
├── notebooks/
│   ├── data_cleaning.ipynb
│   ├── preprocess_fer.ipynb
│   ├── preprocess_mrl.ipynb
│   ├── feature_eng_fer.ipynb
│   ├── feature_eng_mrl.ipynb
│   ├── train_lstm.ipynb
│   └── train_cnn.ipynb
├── music/
├── main.py
├── dashboard.py
└── README.md

## Setup

### 1. Clone Repository
```bash
git clone https://github.com/rubabzulfiqar20052005/IDVS.git
cd IDVS
```

### 2. Create Virtual Environment
```bash
python -m venv idvs_env
idvs_env\Scripts\activate
```

### 3. Install Libraries
```bash
pip install numpy==1.26.4
pip install tensorflow==2.18.0
pip install opencv-python==4.9.0.80
pip install mediapipe==0.10.13
pip install scipy scikit-learn scikit-image
pip install matplotlib pandas joblib
pip install pygame pyttsx3
pip install streamlit seaborn
pip install protobuf==4.25.3
```

### 4. Add Datasets
- **FER2013** → [Kaggle Link](https://www.kaggle.com/datasets/msambare/fer2013)
- **MRL Eye** → [Kaggle Link](https://www.kaggle.com/datasets/prasadvpatil/mrl-dataset)

Place datasets in:

IDVS/datasets/FER2013/
IDVS/datasets/MRL/

FER2013- Only 3 emotions are used (happy,sad,angry)
thats why its accuracy is ~84


### 5. Train Models
Run notebooks in order:
1.data_cleaning.ipynb
2.preprocess_fer.ipynb
3.preprocess_mrl.ipynb
4.feature_eng_fer.ipynb
5.feature_eng_mrl.ipynb
6.train_lstm.ipynb
7.train_cnn.ipynb

### 6. Run System
```bash
# Main System (OpenCV window):
python main.py

# Dashboard (Browser):
streamlit run dashboard.py
```

## Music Setup
Add MP3 files in:
music/calm/    → For angry driver
music/happy/   → For sad driver
music/normal/  → For happy driver

## Results
- LSTM Drowsiness → **~100% accuracy**
- CNN Emotion     → **~84% accuracy**
- Real-time FPS   → **~25-30 FPS**

## Author
**Rubab** | BSCS 6th Semester