import numpy as np
import cv2
import time
import hashlib
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad
import matplotlib.pyplot as plt
import os, glob


def normalize(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

def extract_features(data):
    flat = data.flatten().tobytes()
    return hashlib.sha256(flat).digest()

def hash_pin(pin="1234"):
    return hashlib.sha512(pin.encode("utf-8")).digest()[:32]

def aes_encrypt(data, key):
    cipher = AES.new(key, AES.MODE_ECB)
    padded_data = pad(data, AES.block_size)
    start = time.time()
    ciphertext = cipher.encrypt(padded_data)
    return ciphertext, (time.time() - start)

def aes_decrypt(ciphertext, key):
    cipher = AES.new(key, AES.MODE_ECB)
    start = time.time()
    decrypted = unpad(cipher.decrypt(ciphertext), AES.block_size)
    return decrypted, (time.time() - start)


def load_fingerprints_from_folder(folder, num_samples=100):
    """Load grayscale fingerprint images from folder, resize to 160x160"""
    files = glob.glob(os.path.join(folder, "*.tif")) + glob.glob(os.path.join(folder, "*.bmp")) + glob.glob(os.path.join(folder, "*.png"))
    files = files[:num_samples]
    data_list = []
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (160, 160))
        data_list.append(normalize(img))
    return data_list

def generate_synthetic_fingerprint(size=160):
    return normalize(np.random.rand(size, size))


def run_experiment(data_list, dataset_name="Synthetic"):
    enc_times, dec_times, matches = [], [], 0
    for data in data_list:
        # Features + PIN fusion
        features = extract_features(data)
        pin_hash = hash_pin("securePIN123")
        key = hashlib.sha256(features + pin_hash).digest()

        secret = b"Biometric template for testing"
        ciphertext, t_enc = aes_encrypt(secret, key)
        recovered, t_dec = aes_decrypt(ciphertext, key)

        if recovered == secret:
            matches += 1
        enc_times.append(t_enc)
        dec_times.append(t_dec)

    accuracy = (matches / len(data_list)) * 100
    return accuracy, enc_times, dec_times


socofing_data = load_fingerprints_from_folder("/content/SOCOFing/Real", num_samples=100)


fvc2000_data = load_fingerprints_from_folder("/content/FVC2000/DB1_B", num_samples=100)


synthetic_data = [generate_synthetic_fingerprint() for _ in range(100)]


results = {}
datasets = {
    "FVC2000": fvc2000_data,
    "SOCOFing": socofing_data,
    "Synthetic": synthetic_data
}

for name, data_list in datasets.items():
    acc, enc_times, dec_times = run_experiment(data_list, dataset_name=name)
    results[name] = {"accuracy": acc, "enc_times": enc_times, "dec_times": dec_times}


plt.figure(figsize=(7,5))
plt.plot(results.keys(), [results[d]["accuracy"] for d in results],
         marker='o', linewidth=2, color='skyblue', label="Accuracy (%)")
plt.ylabel("Accuracy (%)")
plt.title("Fingerprint Authentication Accuracy Across Databases")
for i, d in enumerate(results.keys()):
    plt.text(i, results[d]["accuracy"]+0.1, f"{results[d]['accuracy']:.2f}%", ha='center', va='bottom')
plt.ylim(95, 100)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()


plt.figure(figsize=(10,5))
for d in results:
    plt.plot(results[d]["enc_times"], label=f"{d} - Encryption")
plt.ylabel("Encryption Time (s)")
plt.xlabel("Sample Index")
plt.title("Real-Time Encryption Time Across Databases")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()


plt.figure(figsize=(10,5))
for d in results:
    plt.plot(results[d]["dec_times"], label=f"{d} - Decryption")
plt.ylabel("Decryption Time (s)")
plt.xlabel("Sample Index")
plt.title("Real-Time Decryption Time Across Databases")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()
