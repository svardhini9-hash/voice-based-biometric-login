import os
import io
import sys
import time
import json
import getpass
import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa
from sklearn.metrics.pairwise import cosine_similarity
from cryptography.fernet import Fernet

# Config
SAMPLE_RATE = 22050          # librosa default sample rate
DURATION_SEC = 3             # record length for each sample
TEMPLATE_DIR = "templates"   # encrypted templates storage
KEY_FILE = "fernet.key"      # symmetric key file (protect this!)

os.makedirs(TEMPLATE_DIR, exist_ok=True)

# ---------- Key utilities ----------
def ensure_key():
    """Generate a key if not present and return Fernet instance."""
    if not os.path.exists(KEY_FILE):
        key = Fernet.generate_key()
        with open(KEY_FILE, "wb") as f:
            f.write(key)
        print(f"[+] New encryption key generated and saved to '{KEY_FILE}' (keep this safe).")
    else:
        key = open(KEY_FILE, "rb").read().strip()
    return Fernet(key)

fernet = ensure_key()

# ---------- Audio recording ----------
def record_audio(duration=DURATION_SEC, sr=SAMPLE_RATE):
    """Record audio from default microphone and return numpy array (float32)."""
    print(f"[i] Recording for {duration} seconds... Speak now.")
    try:
        recording = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
        sd.wait()
    except Exception as e:
        print("[!] Error recording audio:", e)
        sys.exit(1)
    recording = recording.flatten()
    print("[i] Recording complete.")
    return recording

def save_wav(buf, filename, sr=SAMPLE_RATE):
    sf.write(filename, buf, sr)
    print(f"[i] Saved audio to: {filename}")

# ---------- Feature extraction ----------
def extract_mfcc(audio, sr=SAMPLE_RATE, n_mfcc=20):
    """
    Return a stable, compact template vector for the audio.
    We'll use mean + variance of MFCC coefficients across frames.
    """
    if len(audio) < 1:
        raise ValueError("Empty audio")
    # librosa expects float32/64
    audio = np.asarray(audio, dtype=np.float32)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_var  = np.var(mfcc, axis=1)
    template = np.concatenate([mfcc_mean, mfcc_var])
    # normalize
    norm = np.linalg.norm(template)
    if norm > 0:
        template = template / norm
    return template

# ---------- Template encryption / storage ----------
def encrypt_and_store_template(username, template_vector):
    """
    Save encrypted template bytes to disk in TEMPLATE_DIR/username.dat
    """
    buf = io.BytesIO()
    # save numpy array as binary (np.save to bytes)
    np.save(buf, template_vector)
    buf.seek(0)
    plaintext = buf.read()
    ciphertext = fernet.encrypt(plaintext)
    path = os.path.join(TEMPLATE_DIR, f"{username}.dat")
    with open(path, "wb") as f:
        f.write(ciphertext)
    print(f"[+] Encrypted template saved for user '{username}' -> {path}")

def load_and_decrypt_template(username):
    path = os.path.join(TEMPLATE_DIR, f"{username}.dat")
    if not os.path.exists(path):
        raise FileNotFoundError("No template found for that username.")
    with open(path, "rb") as f:
        ciphertext = f.read()
    plaintext = fernet.decrypt(ciphertext)
    buf = io.BytesIO(plaintext)
    buf.seek(0)
    template_vector = np.load(buf, allow_pickle=True)
    return template_vector

# ---------- Enrollment and Login logic ----------
def enroll(username):
    print(f"\n=== Enrollment for {username} ===")
    audio = record_audio()
    # optional: save wav for debugging
    wav_path = os.path.join(TEMPLATE_DIR, f"{username}_enroll.wav")
    save_wav(audio, wav_path)
    template = extract_mfcc(audio)
    encrypt_and_store_template(username, template)
    print("[+] Enrollment complete.\n")

def login(username, threshold=0.75):
    print(f"\n=== Login attempt for {username} ===")
    try:
        stored = load_and_decrypt_template(username)
    except FileNotFoundError:
        print("[!] No enrolled template found for that username.")
        return False

    audio = record_audio()
    wav_path = os.path.join(TEMPLATE_DIR, f"{username}_login.wav")
    save_wav(audio, wav_path)
    probe = extract_mfcc(audio)

    # compute cosine similarity
    sim = cosine_similarity(stored.reshape(1, -1), probe.reshape(1, -1))[0, 0]
    print(f"[i] Similarity score (cosine): {sim:.4f}")

    if sim >= threshold:
        print("[+] Authentication SUCCESS.")
        return True
    else:
        print("[-] Authentication FAILED.")
        return False

# ---------- Simple CLI ----------
def list_users():
    names = []
    for fname in os.listdir(TEMPLATE_DIR):
        if fname.endswith(".dat"):
            names.append(fname[:-4])
    return names

def main():
    print("Voice Biometric (simple demo) — encrypted template storage")
    print("Options: [1] Enroll  [2] Login  [3] List users  [4] Exit")
    while True:
        choice = input("\nSelect option: ").strip()
        if choice == "1":
            username = input("Enter username to enroll: ").strip()
            if not username:
                print("Enter a non-empty username.")
                continue
            enroll(username)
        elif choice == "2":
            username = input("Enter username to login: ").strip()
            if not username:
                print("Enter a non-empty username.")
                continue
            login(username)
        elif choice == "3":
            users = list_users()
            print("Enrolled users:", users or "(none)")
        elif choice == "4" or choice.lower() in ("q", "quit", "exit"):
            print("Exiting.")
            break
        else:
            print("Unknown option. Choose 1/2/3/4.")

if __name__ == "__main__":
    main()
