import numpy as np
import os
import hashlib
import time
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
from skimage import io, filters
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad


def load_bmp_images(folder_path):
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found.")
        return []
    image_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(".bmp")]
    images = [io.imread(img_path, as_gray=True) for img_path in image_files]
    return images


def preprocess_biometric_data(image):
    return filters.gaussian(image, sigma=1)


def extract_features(image):
    flattened_data = image.flatten().tobytes()
    return hashlib.sha256(flattened_data).hexdigest()


def generate_cryptographic_key(feature, user_pin):
    combined_input = feature + user_pin
    return hashlib.sha256(combined_input.encode()).digest()


def encrypt_data(data, key):
    cipher = AES.new(key, AES.MODE_ECB)
    return cipher.encrypt(pad(data.encode(), AES.block_size))


def decrypt_data(encrypted_data, key):
    cipher = AES.new(key, AES.MODE_ECB)
    return unpad(cipher.decrypt(encrypted_data), AES.block_size).decode()


def test_encryption_decryption(data, key):
    start_time = time.time()
    encrypted_data = encrypt_data(data, key)
    encryption_time = time.time() - start_time

    start_time = time.time()
    decrypted_data = decrypt_data(encrypted_data, key)
    decryption_time = time.time() - start_time

    return decrypted_data == data, encryption_time, decryption_time


dataset_path = "/content/FVC2000_DB4_B"
real_data = load_bmp_images(os.path.join(dataset_path, "real_data"))
train_data = load_bmp_images(os.path.join(dataset_path, "train_data"))
original_data = load_bmp_images(os.path.join(dataset_path, "original"))


all_images = real_data + train_data + original_data
if len(all_images) == 0:
    print("Error: No images found in dataset.")
    exit()


train_images, test_images = train_test_split(all_images, test_size=0.2, random_state=42)


num_samples = 800
results, encryption_times, decryption_times = [], [], []
loss, accuracy_values = [], []
user_pin = "1234"

for i in range(num_samples):
    image = preprocess_biometric_data(train_images[i % len(train_images)])
    feature = extract_features(image)
    key = generate_cryptographic_key(feature, user_pin)
    sensitive_data = "This is a secret message."
    is_correct, encryption_time, decryption_time = test_encryption_decryption(sensitive_data, key)
    results.append(is_correct)
    encryption_times.append(encryption_time)
    decryption_times.append(decryption_time)
    loss.append(1 - is_correct)
    accuracy_values.append(sum(results) / len(results))


accuracy = accuracy_score([1] * num_samples, results)
print(f"Training Accuracy: {accuracy * 100:.2f}%")


plt.figure(figsize=(14, 10))


plt.subplot(2, 2, 1)
plt.plot(encryption_times, label="Encryption Time", color='blue')
plt.plot(decryption_times, label="Decryption Time", color='red')
plt.xlabel("Sample Index")
plt.ylabel("Time (s)")
plt.title("Encryption & Decryption Time")
plt.legend()


plt.subplot(2, 2, 2)
plt.imshow(original_data[0], cmap='gray')
plt.title("Original Fingerprint")
plt.axis('off')


plt.subplot(2, 2, 3)
plt.imshow(real_data[0], cmap='gray')
plt.title("Mismatched Fingerprint")
plt.axis('off')


plt.subplot(2, 2, 4)
plt.plot(loss, label="Loss", linestyle='--')
plt.plot(accuracy_values, label="Accuracy")
plt.xlabel("Sample Index")
plt.ylabel("Value")
plt.title("Loss & Accuracy")
plt.legend()


plt.subplots_adjust(hspace=0.4, wspace=0.4)

plt.show()
