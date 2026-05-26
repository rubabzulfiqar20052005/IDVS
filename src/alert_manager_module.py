import time
import threading
import pygame
import numpy as np
import os
import wave
import struct

BASE_PATH  = r"C:\Users\X280\OneDrive\Desktop\IDVS"
ALARM_PATH = os.path.join(
    BASE_PATH, "music", "alarm.wav")

# ==============================
# ALARM GENERATE
# ==============================
def generate_alarm():
    sample_rate = 44100
    duration    = 1.5
    samples     = []
    for i in range(int(sample_rate * duration)):
        t   = i / sample_rate
        val = int(16000 * (
            np.sin(2 * np.pi * 880  * t) +
            np.sin(2 * np.pi * 1100 * t)))
        val = max(-32767, min(32767, val))
        samples.append(val)
    with wave.open(ALARM_PATH, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        for s in samples:
            f.writeframes(struct.pack('<h', s))
    print("Alarm generated!")

if not os.path.exists(ALARM_PATH):
    generate_alarm()

# ==============================
# VOICE SETUP
# ==============================
try:
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty('rate',   145)
    engine.setProperty('volume', 1.0)
    VOICE_ON = True
except:
    VOICE_ON = False
    print("Voice disabled!")

voice_busy = False

def speak(text):
    global voice_busy
    if not VOICE_ON or voice_busy:
        return
    def _speak():
        global voice_busy
        voice_busy = True
        try:
            engine.say(text)
            engine.runAndWait()
        except:
            pass
        voice_busy = False
    t = threading.Thread(target=_speak)
    t.daemon = True
    t.start()

VOICE_ALERTS = {
    "drowsy_1"   : "Warning! You seem drowsy. Please stay alert!",
    "drowsy_2"   : "Danger! Driver is very drowsy. Please stop!",
    "drowsy_3"   : "Emergency! Pull over immediately!",
    "angry"      : "Please calm down. Take a deep breath!",
    "sad"        : "Stay focused. You can do it!",
    "distracted" : "Eyes on the road! Stay focused!"
}

# ==============================
# ALERT MANAGER
# ==============================
class AlertManager:

    def __init__(self):
        # Drowsiness
        self.drowsy_start  = None
        self.drowsy_level  = 0
        self.alarm_sound   = None
        self.alarm_playing = False

        # Distraction
        self.distract_start = None

        # Voice cooldown
        self.last_voice_time = 0
        self.voice_cooldown  = 6

        # Session stats
        self.drowsy_events   = 0
        self.distract_events = 0
        self.angry_events    = 0
        self.sad_events      = 0
        self.session_start   = time.time()

        print("Alert Manager Ready!")

    # ==============================
    # DROWSINESS — 3 LEVELS
    # ==============================
    def check_drowsiness(self, is_drowsy,
                          music_sys):
        now = time.time()

        if is_drowsy:
            if self.drowsy_start is None:
                self.drowsy_start = now

            duration = now - self.drowsy_start

            if   duration >= 12: new_level = 3
            elif duration >= 7:  new_level = 2
            elif duration >= 3:  new_level = 1
            else:                new_level = 0

            if new_level > self.drowsy_level:
                self.drowsy_level   = new_level
                self.drowsy_events += 1

                # Music band karo
                music_sys.stop_music()

                # Alarm
                self._play_alarm()

                # Voice
                if (now - self.last_voice_time >
                        self.voice_cooldown):
                    speak(VOICE_ALERTS[
                        f"drowsy_{new_level}"])
                    self.last_voice_time = now

            return self.drowsy_level

        else:
            self.drowsy_start = None
            self.drowsy_level = 0
            self._stop_alarm()
            return 0

    # ==============================
    # EMOTION
    # ==============================
    def check_emotion(self, emotion, music_sys):
        now = time.time()

        if emotion == "angry":
            self.angry_events += 1
            music_sys.play_music("angry")
            if (now - self.last_voice_time >
                    self.voice_cooldown):
                speak(VOICE_ALERTS["angry"])
                self.last_voice_time = now

        elif emotion == "sad":
            self.sad_events += 1
            music_sys.play_music("sad")
            if (now - self.last_voice_time >
                    self.voice_cooldown):
                speak(VOICE_ALERTS["sad"])
                self.last_voice_time = now

        elif emotion == "happy":
            music_sys.play_music("happy")

    # ==============================
    # DISTRACTION
    # ==============================
    def check_distraction(self, is_dist):
        now = time.time()

        if is_dist:
            if self.distract_start is None:
                self.distract_start = now

            duration = now - self.distract_start

            if duration >= 2:
                self.distract_events += 1
                if (now - self.last_voice_time >
                        self.voice_cooldown):
                    speak(VOICE_ALERTS["distracted"])
                    self.last_voice_time = now
                return True, duration

            return False, duration
        else:
            self.distract_start = None
            return False, 0.0

    # ==============================
    # ALARM
    # ==============================
    def _play_alarm(self):
        try:
            if not self.alarm_playing:
                self.alarm_sound = \
                    pygame.mixer.Sound(ALARM_PATH)
                self.alarm_sound.set_volume(1.0)
                self.alarm_sound.play(-1)
                self.alarm_playing = True
                print("ALARM ON!")
        except Exception as e:
            print(f"Alarm error: {e}")

    def _stop_alarm(self):
        try:
            if self.alarm_playing:
                if self.alarm_sound:
                    self.alarm_sound.stop()
                self.alarm_playing = False
                print("Alarm OFF!")
        except:
            pass

    # ==============================
    # SESSION STATS
    # ==============================
    def get_session_stats(self):
        duration = time.time() - self.session_start
        minutes  = int(duration // 60)
        seconds  = int(duration % 60)

        penalty = (self.drowsy_events   * 10 +
                   self.distract_events * 5  +
                   self.angry_events    * 3  +
                   self.sad_events      * 2)
        score   = max(0, 100 - penalty)

        if   score >= 90: grade = "Excellent Driver!"
        elif score >= 75: grade = "Good Driver!"
        elif score >= 60: grade = "Average Driver"
        else:             grade = "Drive Carefully!"

        return {
            "duration"   : f"{minutes}m {seconds}s",
            "drowsy"     : self.drowsy_events,
            "distracted" : self.distract_events,
            "angry"      : self.angry_events,
            "sad"        : self.sad_events,
            "score"      : score,
            "grade"      : grade
        }

    def print_session_report(self):
        s = self.get_session_stats()
        print("\n" + "="*40)
        print("    IDVS SESSION REPORT")
        print("="*40)
        print(f"Drive Time    : {s['duration']}")
        print(f"Drowsy Events : {s['drowsy']}")
        print(f"Distractions  : {s['distracted']}")
        print(f"Angry Events  : {s['angry']}")
        print(f"Sad Events    : {s['sad']}")
        print(f"Drive Score   : {s['score']}/100")
        print(f"Grade         : {s['grade']}")
        print("="*40)