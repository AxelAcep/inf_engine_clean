"""
FaceRecognitionEngine — model face/pose recognition (MediaPipe Face
Landmarker + Pose Landmarker) dibungkus sebagai class yang di-fetch
langsung (in-process) oleh PoseController/main.py lewat get_latest_data().

Sebelumnya file ini adalah skrip berdiri sendiri yang mengirim hasil
tracking ke app luar via VMC/OSC (mis. VSeeFace) dan menduplikasi seluruh
math quaternion yang juga ada di tracking_engine.py. Sekarang:
  - Ini SATU-SATUNYA implementasi tracking (tracking_engine.py dihapus).
  - Math quaternion dipakai bersama dari quat_utils.py.
  - Output VMC/OSC jadi opsional (config.VMC_OUTPUT_ENABLED), dipakai kalau
    kamu masih mau parity-test dengan app VSeeFace-style.
  - Debug window (face mesh + pose skeleton) juga opsional
    (config.DEBUG_SHOW_CAMERA_WINDOW).
  - Setiap sumber (face / pose) punya flag "is_face_tracking" /
    "is_pose_tracking" yang otomatis jadi False kalau tidak ada deteksi
    baru selama config.FACE_TRACKING_TIMEOUT_SEC / POSE_TRACKING_TIMEOUT_SEC.
    Flag ini yang dipakai PoseController buat tahu kapan harus balik ke
    pose kalibrasi (idle) alih-alih maksa pakai data tracking basi/kosong.
"""
import queue
import sys
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config
from quat_utils import mat4_to_quat_xyzw, quat_from_basis

# BlazePose 33-point world-landmark indices dipakai buat estimasi orientasi tulang belakang.
_L_SHOULDER, _R_SHOULDER = 11, 12
_L_HIP, _R_HIP = 23, 24

_IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)

# CAP_DSHOW (DirectShow) cuma valid di Windows. Di platform lain (Linux/
# Fedora, macOS) biarkan OpenCV auto-pilih backend terbaik yang ke-compile
# (biasanya V4L2 di Linux) — maksa backend spesifik yang gak kepasang malah
# bikin kamera gagal dibuka sama sekali, bukan cuma pelan.
_CAMERA_BACKEND = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY


class FaceRecognitionEngine:
    def __init__(
        self,
        face_model_path=config.FACE_MODEL_PATH,
        pose_model_path=config.POSE_MODEL_PATH,
        camera_index=config.CAMERA_INDEX,
        squint_offset=config.SQUINT_OFFSET,
        blink_boost=config.BLINK_BOOST,
        blink_trigger=config.BLINK_TRIGGER,
        face_timeout=config.FACE_TRACKING_TIMEOUT_SEC,
        pose_timeout=config.POSE_TRACKING_TIMEOUT_SEC,
        enable_vmc_output=config.VMC_OUTPUT_ENABLED,
        show_debug_window=config.DEBUG_SHOW_CAMERA_WINDOW,
    ):
        self.face_model_path = str(face_model_path)
        self.pose_model_path = str(pose_model_path)
        self.camera_index = camera_index

        self.squint_offset = squint_offset
        self.blink_boost = blink_boost
        self.blink_trigger = blink_trigger
        self.face_timeout = face_timeout
        self.pose_timeout = pose_timeout
        self.enable_vmc_output = enable_vmc_output
        self.show_debug_window = show_debug_window

        # ── State control ──
        self._running = False
        self._thread = None
        self._data_lock = threading.Lock()

        # ── Data hasil tracking terbaru (thread-safe) ──
        self._blendshapes = {}
        self._bones = {
            "Head": _IDENTITY_QUAT,
            "Hips": _IDENTITY_QUAT,
            "Spine": _IDENTITY_QUAT,
            "Neck": _IDENTITY_QUAT,
        }
        self._last_face_ts = None
        self._last_pose_ts = None
        self._face_sample_ms = None
        self._pose_sample_ms = None

        # ── Landmark mentah, hanya dipakai buat debug window ──
        self._debug_face_landmarks = None
        self._debug_pose_landmarks = None

        # ── Timestamp monotonic buat MediaPipe LIVE_STREAM ──
        self._start_time = time.monotonic()
        self._last_ts_ms = 0
        self._ts_lock = threading.Lock()

        # ── Output VMC/OSC opsional ──
        self._osc_thread = None
        self._osc_queue = queue.Queue(maxsize=200) if self.enable_vmc_output else None

    # ─────────────────────────────
    # TIMESTAMP
    # ─────────────────────────────
    def _get_timestamp_ms(self) -> int:
        with self._ts_lock:
            ts = int((time.monotonic() - self._start_time) * 1000)
            if ts <= self._last_ts_ms:
                ts = self._last_ts_ms + 1
            self._last_ts_ms = ts
        return ts

    # ─────────────────────────────
    # CALLBACKS (dipanggil async dari thread MediaPipe)
    # ─────────────────────────────
    def _face_result_callback(self, result, output_image, timestamp_ms):
        with self._data_lock:
            self._blendshapes.clear()
            if result.face_blendshapes:
                for blendshape in result.face_blendshapes[0]:
                    name = blendshape.category_name
                    score = float(blendshape.score)

                    if name in ("eyeSquintLeft", "eyeSquintRight"):
                        score = max(0.0, score - self.squint_offset)
                    elif name in ("eyeBlinkLeft", "eyeBlinkRight") and score > self.blink_trigger:
                        score = min(1.0, score * self.blink_boost)

                    self._blendshapes[name] = score

            if result.facial_transformation_matrixes:
                self._bones["Head"] = mat4_to_quat_xyzw(result.facial_transformation_matrixes[0])

            if result.face_landmarks:
                self._last_face_ts = time.monotonic()
                self._face_sample_ms = timestamp_ms

        if self.show_debug_window:
            self._debug_face_landmarks = result.face_landmarks or None

    def _pose_result_callback(self, result, output_image, timestamp_ms):
        if self.show_debug_window:
            self._debug_pose_landmarks = result.pose_landmarks or None

        if not result.pose_world_landmarks:
            return

        lm = result.pose_world_landmarks[0]
        l_sh = np.array([lm[_L_SHOULDER].x, lm[_L_SHOULDER].y, lm[_L_SHOULDER].z])
        r_sh = np.array([lm[_R_SHOULDER].x, lm[_R_SHOULDER].y, lm[_R_SHOULDER].z])
        l_hip = np.array([lm[_L_HIP].x, lm[_L_HIP].y, lm[_L_HIP].z])
        r_hip = np.array([lm[_R_HIP].x, lm[_R_HIP].y, lm[_R_HIP].z])

        shoulder_mid = (l_sh + r_sh) / 2.0
        hip_mid = (l_hip + r_hip) / 2.0

        spine_up = shoulder_mid - hip_mid
        shoulder_right = r_sh - l_sh
        spine_forward = np.cross(shoulder_right, spine_up)
        spine_quat = quat_from_basis(spine_forward, spine_up)

        with self._data_lock:
            # Pose Landmarker "lite" tidak punya titik leher terpisah — neck
            # dipakai dengan orientasi yang sama dengan spine (cukup untuk
            # goyangan upper-body VTuber, bukan rotasi leher yang presisi).
            self._bones["Hips"] = spine_quat
            self._bones["Spine"] = spine_quat
            self._bones["Neck"] = spine_quat
            self._last_pose_ts = time.monotonic()
            self._pose_sample_ms = timestamp_ms

        if self.enable_vmc_output:
            self._enqueue_bone("Hips", spine_quat)
            self._enqueue_bone("Spine", spine_quat)
            self._enqueue_bone("Neck", spine_quat)

    # ─────────────────────────────
    # OUTPUT VMC/OSC (opsional, default OFF — lihat config.VMC_OUTPUT_ENABLED)
    # ─────────────────────────────
    def _enqueue_blend(self, name, score):
        try:
            self._osc_queue.put_nowait(("blend", name, score))
        except queue.Full:
            pass

    def _enqueue_bone(self, name, quat_xyzw, pos=(0.0, 0.0, 0.0)):
        try:
            self._osc_queue.put_nowait(("bone", name, pos, quat_xyzw))
        except queue.Full:
            pass

    def _osc_sender_loop(self):
        from pythonosc import udp_client
        client = udp_client.SimpleUDPClient(config.VMC_IP, config.VMC_PORT)
        while self._running:
            try:
                item = self._osc_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                kind = item[0]
                if kind == "blend":
                    _, name, score = item
                    client.send_message("/VMC/Ext/Blend/Val", [name, score])
                elif kind == "bone":
                    _, name, pos, quat_xyzw = item
                    client.send_message(
                        "/VMC/Ext/Bone/Pos",
                        [name, pos[0], pos[1], pos[2], *quat_xyzw],
                    )
            except Exception as exc:
                print(f"[WARN] FaceRecognitionEngine: OSC error: {exc}")

    # ─────────────────────────────
    # DEBUG VISUALIZATION (opsional, config.DEBUG_SHOW_CAMERA_WINDOW)
    # ─────────────────────────────
    def _draw_debug_frame(self, frame):
        if self._debug_face_landmarks:
            for face_landmarks in self._debug_face_landmarks:
                proto = landmark_pb2.NormalizedLandmarkList()
                proto.landmark.extend(
                    landmark_pb2.NormalizedLandmark(x=l.x, y=l.y, z=l.z) for l in face_landmarks
                )
                solutions.drawing_utils.draw_landmarks(
                    image=frame,
                    landmark_list=proto,
                    connections=solutions.face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=solutions.drawing_styles.get_default_face_mesh_tesselation_style(),
                )
        if self._debug_pose_landmarks:
            for pose_landmarks in self._debug_pose_landmarks:
                proto = landmark_pb2.NormalizedLandmarkList()
                proto.landmark.extend(
                    landmark_pb2.NormalizedLandmark(x=l.x, y=l.y, z=l.z, visibility=l.visibility)
                    for l in pose_landmarks
                )
                solutions.drawing_utils.draw_landmarks(
                    image=frame,
                    landmark_list=proto,
                    connections=solutions.pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=solutions.drawing_styles.get_default_pose_landmarks_style(),
                )
        cv2.imshow("FaceRecognitionEngine debug", frame)
        cv2.waitKey(1)

    # ─────────────────────────────
    # WORKER THREAD
    # ─────────────────────────────
    def _worker_loop(self):
        cv2.setUseOptimized(True)

        face_options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.face_model_path),
            running_mode=vision.RunningMode.LIVE_STREAM,
            result_callback=self._face_result_callback,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        pose_options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.pose_model_path),
            running_mode=vision.RunningMode.LIVE_STREAM,
            result_callback=self._pose_result_callback,
            output_segmentation_masks=False,
            num_poses=1,
            min_pose_detection_confidence=config.MIN_POSE_DETECTION_CONFIDENCE,
            min_pose_presence_confidence=config.MIN_POSE_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_POSE_TRACKING_CONFIDENCE,
        )

        cap = cv2.VideoCapture(self.camera_index, _CAMERA_BACKEND)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print(f"[ERROR] FaceRecognitionEngine: kamera index {self.camera_index} tidak dapat dibuka.")
            self._running = False
            return

        with vision.FaceLandmarker.create_from_options(face_options) as face_landmarker, \
             vision.PoseLandmarker.create_from_options(pose_options) as pose_landmarker:

            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                ts = self._get_timestamp_ms()

                face_landmarker.detect_async(mp_image, ts)
                pose_landmarker.detect_async(mp_image, ts)

                if self.show_debug_window:
                    self._draw_debug_frame(frame)

                time.sleep(0.005)

        cap.release()
        if self.show_debug_window:
            cv2.destroyAllWindows()

    # ─────────────────────────────
    # PUBLIC INTERFACE
    # ─────────────────────────────
    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

        if self.enable_vmc_output:
            self._osc_thread = threading.Thread(target=self._osc_sender_loop, daemon=True)
            self._osc_thread.start()

        print("[INFO] FaceRecognitionEngine started.")

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._osc_thread and self._osc_thread.is_alive():
            self._osc_thread.join(timeout=2.0)
        print("[INFO] FaceRecognitionEngine stopped.")

    def get_latest_data(self, *, diagnostics=False) -> dict:
        """Snapshot thread-safe dari data tracking terbaru + status deteksi."""
        with self._data_lock:
            now = time.monotonic()
            is_face_tracking = (
                self._last_face_ts is not None and (now - self._last_face_ts) <= self.face_timeout
            )
            is_pose_tracking = (
                self._last_pose_ts is not None and (now - self._last_pose_ts) <= self.pose_timeout
            )
            snapshot = {
                "blendshapes": dict(self._blendshapes),
                "bones": dict(self._bones),
                "is_face_tracking": is_face_tracking,
                "is_pose_tracking": is_pose_tracking,
            }
            if diagnostics:
                elapsed_ms = (now - self._start_time) * 1000
                for source, sample in (("face", self._face_sample_ms), ("pose", self._pose_sample_ms)):
                    snapshot[source + "_sample_ms"] = sample
                    snapshot[source + "_age_ms"] = round(elapsed_ms - sample, 2) if sample is not None else None
            return snapshot


if __name__ == "__main__":
    # Mode standalone: buat verifikasi cepat model face recognition tanpa
    # perlu buka VRM viewer. Nyalain debug window + VMC output.
    engine = FaceRecognitionEngine(show_debug_window=True, enable_vmc_output=True)
    engine.start()
    print("[INFO] Standalone debug mode. Tekan Ctrl+C di terminal buat stop.")
    try:
        while True:
            data = engine.get_latest_data()
            print(
                f"\rface_tracking={data['is_face_tracking']} "
                f"pose_tracking={data['is_pose_tracking']} "
                f"blendshapes={len(data['blendshapes'])}   ",
                end="",
            )
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[INFO] Stop.")
    finally:
        engine.stop()
