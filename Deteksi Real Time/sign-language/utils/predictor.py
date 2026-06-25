# =====================================
# IMPORT LIBRARY
# =====================================

# OpenCV untuk pengolahan citra
import cv2

# MediaPipe untuk deteksi landmark tubuh
import mediapipe as mp

# NumPy untuk manipulasi data numerik
import numpy as np

# Joblib untuk memuat model machine learning
import joblib

# Menghilangkan warning yang tidak diperlukan
import warnings

warnings.filterwarnings("ignore")


# =====================================
# MEMUAT MODEL KLASIFIKASI
# =====================================

# Model klasifikasi huruf bahasa isyarat
model_huruf = joblib.load("model/model_alfabet.pkl")

# Model klasifikasi angka bahasa isyarat
model_angka = joblib.load("model/model_angka.pkl")

# Model klasifikasi kata bahasa isyarat
model_kata = joblib.load("model/model_data_kata.pkl")


# =====================================
# LABEL HASIL KLASIFIKASI KATA
# =====================================

LABEL_KATA = {
    0: "berjalan",
    1: "berpikir",
    2: "jam_tangan",
    3: "kanan",
    4: "kiri",
    5: "mandi",
    6: "mikrofon",
    7: "saya",
    8: "telepon",
    9: "tidur",
}


# =====================================
# INISIALISASI MEDIAPIPE HOLISTIC
# =====================================

# Memanggil modul Holistic MediaPipe
mp_holistic = mp.solutions.holistic

# Membuat objek deteksi Holistic
holistic = mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Landmark wajah yang digunakan
FACE_POINTS = [1, 33, 61, 199, 263]

# Landmark pose tubuh yang digunakan
POSE_POINTS = [11, 12, 13, 14, 15]


# =====================================
# FUNGSI UTAMA PREDIKSI
# =====================================

def predict(frame, mode="huruf"):

    # Mengubah warna gambar BGR menjadi RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Melakukan deteksi landmark menggunakan MediaPipe
    result = holistic.process(rgb)

    # Nilai default prediksi
    pred = "-"


    # =====================================
    # MODE KLASIFIKASI HURUF DAN ANGKA
    # =====================================

    if mode in ["huruf", "angka"]:

        # Mengambil tangan kanan atau kiri yang terdeteksi
        hand = result.right_hand_landmarks or result.left_hand_landmarks

        if hand:

            # =====================================
            # MODE HURUF
            # =====================================

            if mode == "huruf":

                data = []

                # Mengambil koordinat landmark tangan
                for lm in hand.landmark:
                    data += [lm.x, lm.y]

                # Memastikan jumlah fitur sesuai
                if len(data) == 42:

                    data = np.array(data).reshape(1, -1)

                    # Prediksi huruf
                    pred = str(model_huruf.predict(data)[0])


            # =====================================
            # MODE ANGKA
            # =====================================

            elif mode == "angka":

                lm_list = hand.landmark

                data = []

                # Menjadikan landmark pergelangan tangan
                # sebagai titik referensi
                base_x = lm_list[0].x
                base_y = lm_list[0].y

                # Normalisasi posisi landmark
                for lm in lm_list:
                    data += [lm.x - base_x, lm.y - base_y]

                data = np.array(data)

                data = data - np.min(data)

                if np.max(data) != 0:
                    data = data / np.max(data)

                data = data.tolist()

                # Fungsi menghitung jarak Euclidean
                def dist(a, b):
                    return ((a.x - b.x)**2 + (a.y - b.y)**2) ** 0.5

                # Menambahkan fitur jarak antar ujung jari
                data.append(dist(lm_list[4], lm_list[8]))
                data.append(dist(lm_list[8], lm_list[12]))
                data.append(dist(lm_list[12], lm_list[16]))
                data.append(dist(lm_list[16], lm_list[20]))

                data = np.array(data).reshape(1, -1)

                # Prediksi angka
                pred = str(model_angka.predict(data)[0])


    # =====================================
    # MODE KLASIFIKASI KATA
    # =====================================

    elif mode == "kata":

        data = []

        # Mengambil landmark tangan kiri
        if result.left_hand_landmarks:
            for lm in result.left_hand_landmarks.landmark:
                data += [lm.x, lm.y]
        else:
            data += [0.0] * 42

        # Mengambil landmark tangan kanan
        if result.right_hand_landmarks:
            for lm in result.right_hand_landmarks.landmark:
                data += [lm.x, lm.y]
        else:
            data += [0.0] * 42

        # Mengambil landmark wajah
        if result.face_landmarks:
            for i in FACE_POINTS:
                lm = result.face_landmarks.landmark[i]
                data += [lm.x, lm.y]
        else:
            data += [0.0] * 10

        # Mengambil landmark pose tubuh
        if result.pose_landmarks:
            for i in POSE_POINTS:
                lm = result.pose_landmarks.landmark[i]
                data += [lm.x, lm.y]
        else:
            data += [0.0] * 10

        # Memastikan jumlah fitur sesuai
        if len(data) == 104:

            data = np.array(data).reshape(1, -1)

            # Prediksi indeks kelas
            pred_idx = int(model_kata.predict(data)[0])

            # Mengubah indeks menjadi label kata
            pred = LABEL_KATA.get(pred_idx, f"?{pred_idx}")


    # =====================================
    # MENGEMBALIKAN HASIL PREDIKSI
    # =====================================

    return pred