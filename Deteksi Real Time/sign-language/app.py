# =====================================
# IMPORT LIBRARY
# =====================================

from flask import Flask, render_template, request, jsonify
from utils.predictor import predict
import numpy as np
import cv2
import base64
import os


# =====================================
# INISIALISASI APLIKASI FLASK
# =====================================

app = Flask(__name__)


# =====================================
# MODE DEFAULT
# =====================================

current_mode = "huruf"


# =====================================
# HALAMAN UTAMA WEBSITE
# =====================================

@app.route("/")
def home():
    return render_template("index.html")


# =====================================
# API UNTUK MENGUBAH MODE KLASIFIKASI
# =====================================

@app.route("/set_mode", methods=["POST"])
def set_mode():

    global current_mode

    data         = request.json
    current_mode = data["mode"]

    return jsonify({"success": True})


# =====================================
# API UNTUK PREDIKSI GAMBAR
# =====================================

@app.route("/predict", methods=["POST"])
def do_predict():

    global current_mode

    data       = request.json
    image_data = data["image"]

#mengubah kiriman data gambar yang berbentuk teks dari halaman website, 
# menjadi bentuk gambar visual utuh di server agar bisa dibaca dan diproses oleh model
    # Menghapus header Base64(teks berkode)
    image_data = image_data.split(",")[1]

    # Mengubah Base64 menjadi byte
    img_bytes = base64.b64decode(image_data)

    # Mengubah byte menjadi array NumPy
    np_arr = np.frombuffer(img_bytes, np.uint8)

    # Mengubah array menjadi gambar OpenCV
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # =====================================
    # PROSES PREDIKSI
    # =====================================

    hasil = predict(frame, current_mode)

    # =====================================
    # MENGIRIM HASIL KE WEBSITE
    # =====================================

    return jsonify({
        "prediction": hasil
    })


# =====================================
# API UNTUK MENGAMBIL DAFTAR GAMBAR PANDUAN
# =====================================

@app.route("/panduan/<mode>")
def panduan(mode):

    # Folder gambar sesuai mode
    folder = os.path.join("static", "images", mode)

    if not os.path.exists(folder):
        return jsonify({"items": []})

    ekstensi_valid = {".jpg", ".jpeg", ".png", ".webp"}
    items = []

    for filename in sorted(os.listdir(folder)):
        ext = os.path.splitext(filename)[1].lower()
        if ext in ekstensi_valid:
            label = os.path.splitext(filename)[0]  # nama file = label
            items.append({
                "label": label,
                "url"  : f"/static/images/{mode}/{filename}"
            })

    return jsonify({"items": items})


# =====================================
# MENJALANKAN SERVER FLASK
# =====================================

if __name__ == "__main__":
    app.run(debug=True)