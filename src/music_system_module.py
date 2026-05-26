import os
import random
import pygame
import time

BASE_PATH  = r"C:\Users\X280\OneDrive\Desktop\IDVS"
MUSIC_PATH = os.path.join(BASE_PATH, "music")

EMOTION_FOLDERS = {
    "angry" : os.path.join(MUSIC_PATH, "calm"),
    "sad"   : os.path.join(MUSIC_PATH, "happy"),
    "happy" : os.path.join(MUSIC_PATH, "normal")
}

current_emotion = None
current_song    = None
played_songs    = {"angry":[], "sad":[], "happy":[]}
mixer_ready     = False

def init_mixer():
    global mixer_ready
    if not mixer_ready:
        try:
            pygame.mixer.init(
                frequency=44100,
                size=-16,
                channels=2,
                buffer=2048
            )
            mixer_ready = True
        except Exception as e:
            print(f"Mixer init error: {e}")

def get_songs(emotion):
    folder = EMOTION_FOLDERS.get(emotion)
    if not folder or not os.path.exists(folder):
        return []
    return [f for f in os.listdir(folder)
            if f.lower().endswith('.mp3')]

def play_music(emotion):
    global current_emotion
    global current_song
    global played_songs

    init_mixer()

    # Same emotion chal rahi hai — mat badlo!
    if (emotion == current_emotion and
            pygame.mixer.music.get_busy()):
        return

    songs = get_songs(emotion)
    if not songs:
        print(f"No songs: {emotion}")
        return

    if emotion not in played_songs:
        played_songs[emotion] = []

    if len(played_songs[emotion]) >= len(songs):
        played_songs[emotion] = []

    remaining = [s for s in songs
                 if s not in played_songs[emotion]]
    if not remaining:
        remaining = songs
        played_songs[emotion] = []

    song      = random.choice(remaining)
    played_songs[emotion].append(song)
    song_path = os.path.join(
        EMOTION_FOLDERS[emotion], song)

    try:
        pygame.mixer.music.stop()
        pygame.mixer.music.load(song_path)
        pygame.mixer.music.set_volume(0.7)
        pygame.mixer.music.play()
        pygame.mixer.music.set_endevent(
            pygame.USEREVENT)
        current_emotion = emotion
        current_song    = song
        print(f"Playing [{emotion}]: {song}")
    except Exception as e:
        print(f"Music error: {e}")

def stop_music():
    global current_emotion, current_song
    try:
        pygame.mixer.music.stop()
    except:
        pass
    current_emotion = None
    current_song    = None

def is_playing():
    try:
        return pygame.mixer.music.get_busy()
    except:
        return False

def get_current_song():
    return current_song