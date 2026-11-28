"""
Satu tempat untuk SEMUA yang perlu di-kalibrasi/di-ubah: path file, ukuran
window, kamera, warna background, kalibrasi pose tulang, dan parameter
tracking. Ubah nilai di sini — jangan cari-cari konstanta di tengah logic.
"""
import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────
# PATH
# Semua path relatif ke lokasi file config.py ini (bukan ke cwd), supaya
# app tetap jalan benar tidak peduli dari folder mana kamu menjalankannya.
# ─────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent

# Override lewat environment supaya lokasi model di Fedora tidak harus
# mengikuti susunan folder mesin lama. Path relatif tetap dihitung dari repo.
VRM_PATH = (BASE_DIR / Path(os.environ.get(
    "VRM_PATH", "Model/Alice-2.0-52Blendshape.vrm"
)).expanduser()).resolve()
FACE_MODEL_PATH = BASE_DIR / "face_landmarker.task"
POSE_MODEL_PATH = BASE_DIR / "pose_landmarker_lite.task"

# ─────────────────────────────────────────────────────────────────────────
# WINDOW & KAMERA
# ─────────────────────────────────────────────────────────────────────────
WINDOW_TITLE = "VRM Viewer"
WINDOW_SIZE = (1280, 720)
ASPECT_RATIO = 16 / 9

# Warna background viewport (RGB, 0.0 - 1.0). Ganti ini buat kalibrasi
# background — nanti kalau mau background image/chroma-key, tinggal tambah
# opsi baru di sini dan dipakai di main.py.
BACKGROUND_COLOR = (0.10, 0.10, 0.10)

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# ─────────────────────────────────────────────────────────────────────────
# FACE / POSE RECOGNITION MODEL (FaceRecognitionEngine di modelmonitorv2.py)
# ─────────────────────────────────────────────────────────────────────────
SQUINT_OFFSET = 0.2          # kompensasi false-positive eyeSquint
BLINK_BOOST = 1.4            # penguat skor blink biar kelipan kelihatan tegas
BLINK_TRIGGER = 0.2          # ambang mulai nge-boost blink
EYE_BLINK_FLOOR = 0.10       # tahan kelopak terbuka saat skor netral berisik
EYE_GAZE_FLOOR = 0.06        # abaikan selisih kecil antara dua arah berlawanan
EYE_BLINK_SPEED = 48.0       # per detik, agar kedip singkat tetap terbaca
EYE_GAZE_SPEED = 18.0        # per detik, redam getaran iris saat menatap

MIN_POSE_DETECTION_CONFIDENCE = 0.3
MIN_POSE_PRESENCE_CONFIDENCE = 0.3
MIN_POSE_TRACKING_CONFIDENCE = 0.3

# Kalau tidak ada callback face/pose baru dalam N detik ini, dianggap
# "hilang deteksi" -> PoseController balik ke pose kalibrasi (idle),
# bukan freeze di rotasi terakhir. Ini yang bikin idle gak "ngaco" saat
# tidak ada orang di depan kamera.
FACE_TRACKING_TIMEOUT_SEC = 0.5
POSE_TRACKING_TIMEOUT_SEC = 0.5

# Output opsional ke app luar via VMC/OSC protocol (mis. VSeeFace).
# Default OFF karena pipeline ini sekarang fetch langsung in-process ke
# renderer VRM sendiri, tidak perlu network hop ke app lain.
VMC_OUTPUT_ENABLED = False
VMC_IP = "127.0.0.1"
VMC_PORT = 39539

# Tampilkan window cv2 debug (face mesh + pose skeleton) berdampingan
# dengan viewer 3D. Berguna buat lihat apakah kamera/model face recognition
# benar-benar mendeteksi sesuatu.
DEBUG_SHOW_CAMERA_WINDOW = False

# ─────────────────────────────────────────────────────────────────────────
# POSE SMOOTHING
# ─────────────────────────────────────────────────────────────────────────
SMOOTHING_SPEED = 12.0  # makin besar = makin cepat mengejar target (kurang lag, lebih jitter)

# Batas kecepatan rotasi (derajat/detik) yang boleh ditempuh model per detik,
# TERLEPAS dari seberapa jauh/cepat data tracking berubah. Ini yang membuat
# gerakan tetap kelihatan mulus walau kepala kamu berputar sangat cepat atau
# hasil tracking tiba-tiba melompat (jitter/mispredict) — pergerakan visual
# dibatasi, tidak "teleport" ke posisi baru dalam 1 frame.
# Turunkan nilainya kalau masih kerasa terlalu kenceng/tidak natural.
MAX_ANGULAR_SPEED_DEG = 360.0

# Safety limit (derajat, total sudut dari posisi netral/recenter) — dipakai
# buat mencegah tulang berputar sampai "patah" akibat hasil tracking yang
# gak realistis. Diukur relatif ke posisi netral terakhir (lihat
# PoseController.recenter() — tombol reset di viewer, default key SPACE).
MAX_ROTATION_LIMITS = {
    "Head": 60.0,
    "Neck": 30.0,
    "Spine": 25.0,
    "Hips": 30.0,
    "leftUpperArm": 110.0,
    "rightUpperArm": 110.0,
}

# Skala pergerakan per-bone (0.0 - 1.0) — berapa persen rotasi mentah dari
# tracking yang benar-benar diteruskan ke tulang. Bone yang gak disebut di
# sini default 1.0 (rotasi mentah diteruskan seutuhnya, seperti Head).
#
# Badan biasanya diset kecil (~0.3-0.5) karena secara natural badan cuma
# perlu "serong sedikit" ikut gerakan kamera, bukan 1:1 seperti kepala —
# ini juga otomatis meredam sebagian jitter karena noise ikut terskala kecil.
TRACKING_SENSITIVITY = {
    "Hips": 0.4,
    "Spine": 0.4,
    "Neck": 0.5,
}

# Dead-zone (derajat) — deviasi dari posisi netral di bawah angka ini
# dianggap noise/jitter kecil dan diabaikan (dipaksa diam), bukan diteruskan
# ke bone. Ini obat utama buat gerakan "geter-geter" saat badan sebenarnya
# diam tapi hasil deteksi pose landmark goyang-goyang tipis.
TRACKING_DEADZONE_DEG = {
    "Hips": 3.0,
    "Spine": 3.0,
    "Neck": 3.0,
}

# Smoothing speed khusus per-bone (override SMOOTHING_SPEED global di atas).
# Badan dibuat lebih "berat"/lambat mengejar target (angka lebih kecil)
# supaya noise frame-ke-frame dari pose landmark ke-filter, gak keliatan
# geter-geter — beda dengan kepala yang perlu responsif (SMOOTHING_SPEED).
BONE_SMOOTHING_SPEED = {
    "Hips": 5.0,
    "Spine": 5.0,
    "Neck": 6.0,
}

# ─────────────────────────────────────────────────────────────────────────
# KALIBRASI POSE IDLE (offset dasar tiap tulang, dalam derajat)
# Pitch = sumbu X (nunduk/tengadah), Yaw = sumbu Y (geleng/noleh),
# Roll = sumbu Z (miring). Ini yang dipakai sebagai pose "idle" saat tidak
# ada tracking aktif. Kalibrasi ulang sesuai VRM kamu di sini, atau pakai
# pose_tuner.py secara live lalu salin hasil print_preset() ke sini.
# ─────────────────────────────────────────────────────────────────────────
BONE_CALIBRATION = {
    # --- BADAN & KEPALA ---
    "Hips":           {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "Spine":          {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "Chest":          {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "Neck":           {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "Head":           {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},

    # --- TANGAN KIRI ---
    "leftShoulder":   {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "leftUpperArm":   {"pitch": 0.0, "yaw": 0.0, "roll": 60.0},   # turunkan dari T-pose
    "leftLowerArm":   {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "leftHand":       {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},

    # --- TANGAN KANAN ---
    "rightShoulder":  {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "rightUpperArm":  {"pitch": 0.0, "yaw": 0.0, "roll": -60.0},  # turunkan dari T-pose
    "rightLowerArm":  {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "rightHand":      {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},

    # --- KAKI KIRI ---
    "leftUpperLeg":   {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "leftLowerLeg":   {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "leftFoot":       {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},

    # --- KAKI KANAN ---
    "rightUpperLeg":  {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "rightLowerLeg":  {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
    "rightFoot":      {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
}

# Bone yang boleh dituning live lewat pose_tuner.py (mode 'T' di viewer).
TUNABLE_BONES = [
    "leftUpperArm", "rightUpperArm",
    "leftLowerArm", "rightLowerArm",
    "leftHand", "rightHand",
    "spine", "chest", "neck", "head",
]

# ─────────────────────────────────────────────────────────────────────────
# SKINNING
# ─────────────────────────────────────────────────────────────────────────
MAX_JOINTS = 128  # naikkan kalau ada skin VRM dengan joint lebih banyak dari ini

# ─────────────────────────────────────────────────────────────────────────
# SPRING BONE PHYSICS (VRM0.x secondaryAnimation — rambut, rok, bust, tali
# hoodie/hood). Parameter fisika per-chain (stiffness, gravity, drag, hit
# radius) sudah di-author di dalam file .vrm sendiri; konstanta di bawah ini
# cuma kontrol GLOBAL di atasnya, biar bisa tuning "kekakuan keseluruhan"
# tanpa perlu re-export ulang file VRM.
# ─────────────────────────────────────────────────────────────────────────

# Master switch. False = balik ke rambut/rok rigid seperti sebelum fitur ini
# ada — dipakai buat A/B compare atau kalau physics-nya bikin gerakan aneh
# di VRM tertentu.
ENABLE_SPRING_BONE_PHYSICS = True

# Batas dt (detik) yang dipakai simulasi fisika per frame, TERLEPAS dari
# frame_time asli moderngl_window. Window yang di-drag/resize atau nge-lag
# bisa bikin frame_time melonjak (mis. 0.5s) — kalau dt sebesar itu langsung
# masuk rumus fisika, rambut/rok bisa "nyentak" ekstrim satu frame. 1/30s
# masih smooth secara visual tapi cukup kecil buat jaga simulasi stabil.
SPRING_BONE_MAX_DT = 1.0 / 30.0

# Multiplier GLOBAL di atas gravityPower/stiffiness yang di-author di VRM.
# 1.0 = pakai apa adanya dari file VRM. Naikkan GRAVITY_SCALE kalau rambut
# kerasa "kaku"/kurang jatuh natural; turunkan STIFFNESS_SCALE kalau gerakan
# rambut/rok kerasa terlalu "lembek"/nyangkut lama sebelum balik ke rest.
SPRING_BONE_GRAVITY_SCALE = 1.0
SPRING_BONE_STIFFNESS_SCALE = 1.0

# Fallback panjang virtual (meter) buat leaf node fisika yang translasinya
# nyaris nol — murni safety net anti div-by-zero kalau suatu saat ganti VRM
# lain (di model saat ini translasi leaf terkecil masih jauh di atas nilai ini).
SPRING_BONE_MIN_TAIL_LENGTH = 0.02
