"""
PoseController — menghitung matrix tulang (joint matrices) VRM dari dua
sumber yang dicampur (blend):
  1. Kalibrasi pose idle (config.BONE_CALIBRATION) — dipakai sebagai basis,
     dan sebagai fallback saat tidak ada tracking aktif.
  2. Data live dari FaceRecognitionEngine (modelmonitorv2.py) — dicampur di
     atas basis kalibrasi, hanya untuk tulang yang benar-benar sedang
     terdeteksi (lihat catatan "is_face_tracking" / "is_pose_tracking" di
     bawah).
"""
import glm

import config
from vrm_loader import get_accessor_data
from quat_utils import euler_to_quat, clamp_quat_angle
from spring_bone import SpringBoneSystem

MAX_JOINTS = config.MAX_JOINTS

# Tulang yang datanya berasal dari face landmarker (head-transformation-matrix)
# vs. dari pose landmarker (basis vector bahu/pinggul). Dipakai untuk
# menentukan flag tracking mana ("is_face_tracking" / "is_pose_tracking")
# yang relevan buat tiap bone saat memutuskan pakai data live atau fallback
# ke pose kalibrasi.
_FACE_TRACKED_BONES = {"head"}
_POSE_TRACKED_BONES = {"hips", "spine", "neck"}


class Node:
    __slots__ = ("index", "translation", "rotation", "scale", "children", "parent")

    def __init__(self, index, translation, rotation, scale):
        self.index = index
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
        self.children = []
        self.parent = None

    def local_matrix(self, pose_delta=None):
        # Rotasi Dasar VRM * Delta Tracking
        r = self.rotation if pose_delta is None else self.rotation * pose_delta

        t = glm.translate(glm.mat4(1.0), self.translation)
        rot = glm.mat4_cast(r)
        s = glm.scale(glm.mat4(1.0), self.scale)
        return t * rot * s


def _build_node_tree(vrm):
    nodes = {}
    for i, n in enumerate(vrm.nodes):
        translation = glm.vec3(*(n.translation or [0.0, 0.0, 0.0]))
        if n.rotation:
            x, y, z, w = n.rotation
            rotation = glm.quat(w, x, y, z)
        else:
            rotation = glm.quat()
        scale = glm.vec3(*(n.scale or [1.0, 1.0, 1.0]))
        nodes[i] = Node(i, translation, rotation, scale)

    for i, n in enumerate(vrm.nodes):
        for child_idx in (n.children or []):
            nodes[i].children.append(nodes[child_idx])
            nodes[child_idx].parent = nodes[i]

    roots = [n for n in nodes.values() if n.parent is None]
    return nodes, roots


def _build_humanoid_map(vrm):
    vrm_ext = getattr(vrm, "extensions", {})
    if isinstance(vrm_ext, dict):
        vrm_0 = vrm_ext.get("VRM", {})
        bones = vrm_0.get("humanoid", {}).get("humanBones", [])
        mapping = {}
        for b in bones:
            b_name = b.get("bone")
            n_idx = b.get("node")
            if b_name and n_idx is not None:
                mapping[b_name.lower()] = n_idx
                mapping[b_name] = n_idx
        return mapping
    return {}


class PoseController:
    def __init__(self, vrm, buffer_data, smoothing_speed=config.SMOOTHING_SPEED):
        self.nodes, self.roots = _build_node_tree(vrm)
        self.humanoid_map = _build_humanoid_map(vrm)

        # Salin dari config supaya tune_bone() di instance ini tidak
        # mengubah config.BONE_CALIBRATION global.
        self.calibration = {name: dict(angles) for name, angles in config.BONE_CALIBRATION.items()}
        self.rotation_limits = config.MAX_ROTATION_LIMITS

        self.target_rotations = {}
        self.current_rotations = {}
        self.smoothing_speed = smoothing_speed
        self.max_angular_speed = config.MAX_ANGULAR_SPEED_DEG

        # Per-bone override buat sensitivitas/dead-zone/smoothing (dipakai
        # terutama buat body tracking — lihat config.TRACKING_SENSITIVITY dkk).
        # bone_name di sini pakai nama key persis seperti yang muncul di
        # tracking_data["bones"] (mis. "Hips"), BUKAN nama humanoid VRM.
        self.tracking_sensitivity = dict(config.TRACKING_SENSITIVITY)
        self.tracking_deadzone_deg = dict(config.TRACKING_DEADZONE_DEG)
        self.bone_smoothing_speed = {}
        for bone_name, speed in config.BONE_SMOOTHING_SPEED.items():
            node_idx = self._node_idx_for(bone_name)
            if node_idx is not None:
                self.bone_smoothing_speed[node_idx] = speed

        # ── Recenter / kalibrasi "lurus ke depan" ──
        # tracking_reference[node_idx]: orientasi mentah tracking yang dianggap
        # "netral" — pergerakan berikutnya dihitung SEBAGAI DELTA dari titik
        # ini, bukan orientasi absolut MediaPipe. Diisi otomatis begitu
        # tracking pertama kali terdeteksi (atau saat terdeteksi lagi setelah
        # hilang), dan bisa dipaksa ulang lewat recenter() (tombol reset).
        self.tracking_reference = {}
        self._last_raw_tracking_q = {}
        self._face_was_tracking = False
        self._pose_was_tracking = False

        self.base_offsets = self._build_offset_quaternions()
        self.reset_pose()

        # Build skins
        self.skins = []
        for skin in (vrm.skins or []):
            joints = list(skin.joints)
            if skin.inverseBindMatrices is not None:
                raw = get_accessor_data(vrm, skin.inverseBindMatrices, buffer_data).astype("float32")
                inv_bind = [glm.mat4(*m) for m in raw]
            else:
                inv_bind = [glm.mat4(1.0) for _ in joints]

            if len(joints) > MAX_JOINTS:
                raise ValueError(f"Skin punya {len(joints)} joints, naikin config.MAX_JOINTS!")

            self.skins.append({"joints": joints, "inverse_bind": inv_bind})

        # Fisika objek sekunder (rambut/rok/bust/hood) dari VRM.secondaryAnimation.
        # Butuh instance `self.nodes` yang SAMA (bukan tree baru) supaya index
        # node konsisten dengan cache yang ditulis _world().
        self.spring_bones = SpringBoneSystem(vrm, self.nodes)

    # ─────────────────────────────
    # KALIBRASI
    # ─────────────────────────────
    def _node_idx_for(self, bone_name: str):
        return self.humanoid_map.get(bone_name) or self.humanoid_map.get(bone_name.lower())

    def _build_offset_quaternions(self):
        """Konversi seluruh nilai derajat di self.calibration jadi Quaternions."""
        offsets = {}
        for bone_name, angles in self.calibration.items():
            node_idx = self._node_idx_for(bone_name)
            if node_idx is not None:
                offsets[node_idx] = euler_to_quat(
                    angles.get("pitch", 0.0), angles.get("yaw", 0.0), angles.get("roll", 0.0)
                )
        return offsets

    def tune_bone(self, bone_name: str, pitch=0.0, yaw=0.0, roll=0.0):
        """
        Runtime tuning: ubah offset kalibrasi tulang secara dinamis.
        Contoh: pose.tune_bone("leftUpperArm", roll=-80.0)
        """
        if bone_name not in self.calibration:
            self.calibration[bone_name] = {}
        self.calibration[bone_name].update(pitch=pitch, yaw=yaw, roll=roll)

        node_idx = self._node_idx_for(bone_name)
        if node_idx is not None:
            self.base_offsets[node_idx] = euler_to_quat(pitch, yaw, roll)

    def reset_pose(self):
        """Reset target & current rotation semua tulang balik ke pose kalibrasi (idle)."""
        for node_idx, offset_q in self.base_offsets.items():
            self.target_rotations[node_idx] = offset_q
            self.current_rotations[node_idx] = offset_q

    def set_bone_rotation(self, bone_name: str, quat: glm.quat):
        """Set rotasi tulang secara langsung — dipakai PoseTuner untuk preview pose manual."""
        node_idx = self._node_idx_for(bone_name)
        if node_idx is not None:
            self.target_rotations[node_idx] = quat
            self.current_rotations[node_idx] = quat

    def recenter(self):
        """
        Tombol/aksi "Reset": paksa pose balik ke idle SEKARANG (tanpa nunggu
        smoothing), dan jadikan orientasi tracking saat ini sebagai acuan
        "lurus ke depan" yang baru. Pergerakan tracking sesudah ini dihitung
        relatif dari titik ini, bukan orientasi absolut dari model tracking.
        """
        for node_idx, base_q in self.base_offsets.items():
            if node_idx in self._last_raw_tracking_q:
                self.tracking_reference[node_idx] = self._last_raw_tracking_q[node_idx]
            self.target_rotations[node_idx] = base_q
            self.current_rotations[node_idx] = base_q

        # Snap fisika rambut/rok/dll juga, biar gak "nyentak" gara-gara badan
        # tiba-tiba pindah posisi instan. Dieksekusi di update() berikutnya
        # (butuh cache world matrix pasca-recenter yang belum tersedia di sini).
        self.spring_bones.request_reset()

    # ─────────────────────────────
    # TRACKING LIVE
    # ─────────────────────────────
    def apply_tracking_data(self, tracking_data: dict, is_mediapipe: bool = True):
        if not tracking_data or "bones" not in tracking_data:
            return

        bones = tracking_data.get("bones", {})
        # Default True kalau sumber data tidak menyertakan flag ini (backward
        # compatible dengan sumber tracking custom yang belum kasih flag).
        is_face_tracking = tracking_data.get("is_face_tracking", True)
        is_pose_tracking = tracking_data.get("is_pose_tracking", True)

        # Auto-recenter: begitu tracking baru mulai terdeteksi (transisi
        # dari "hilang" -> "kedetect"), pakai orientasi tracking saat itu
        # sebagai acuan netral yang baru. Efeknya: tiap kali kamu balik lagi
        # ke depan kamera, posisi awal selalu idle/netral dulu, gerakan baru
        # ngefek relatif dari situ — bukan lompat ke orientasi absolut.
        face_just_started = is_face_tracking and not self._face_was_tracking
        pose_just_started = is_pose_tracking and not self._pose_was_tracking
        self._face_was_tracking = is_face_tracking
        self._pose_was_tracking = is_pose_tracking

        # Koreksi sumbu MediaPipe -> OpenGL (khusus data yang datang dari
        # MediaPipe, dipakai LU sendiri, JANGAN diubah tanpa re-kalibrasi).
        fix_rot = glm.angleAxis(glm.radians(180.0), glm.vec3(0, 1, 0)) * glm.angleAxis(
            glm.radians(180.0), glm.vec3(1, 0, 0)
        )
        fix_head = fix_rot  # kepala pakai koreksi sumbu yang sama

        for bone_name, raw_quat in bones.items():
            node_idx = self._node_idx_for(bone_name)
            if node_idx is None:
                continue

            base_q = self.base_offsets.get(node_idx, glm.quat())
            bone_lower = bone_name.lower()

            # ── Cek apakah tulang ini benar-benar sedang terdeteksi ──
            # Kalau tidak (kamera off / tidak ada orang / model belum sempat
            # deteksi), JANGAN paksa pakai data placeholder (identity) yang
            # akan ketimpa koreksi sumbu di bawah — itu penyebab pose idle
            # jadi "ngaco". Jatuh balik ke pose kalibrasi murni.
            if bone_lower in _FACE_TRACKED_BONES and not is_face_tracking:
                self.target_rotations[node_idx] = base_q
                continue
            if bone_lower in _POSE_TRACKED_BONES and not is_pose_tracking:
                self.target_rotations[node_idx] = base_q
                continue

            if not raw_quat or len(raw_quat) != 4:
                continue

            x, y, z, w = raw_quat
            if is_mediapipe:
                # FIX PITCH KEBALIK: 'x' -> '-x' biar pas nengok atas tetap atas.
                q_raw = glm.quat(w, -x, y, z)
                tracking_q = fix_rot * q_raw
            else:
                q_raw = glm.quat(w, x, y, z)
                tracking_q = q_raw

            if bone_lower == "head":
                tracking_q = fix_head * tracking_q

            self._last_raw_tracking_q[node_idx] = tracking_q

            # Auto-recenter tulang ini kalau grup trackingnya baru mulai lagi.
            if (bone_lower in _FACE_TRACKED_BONES and face_just_started) or (
                bone_lower in _POSE_TRACKED_BONES and pose_just_started
            ):
                self.tracking_reference[node_idx] = tracking_q

            # Hitung delta RELATIF ke titik netral (hasil recenter terakhir),
            # bukan orientasi absolut dari model tracking. Ini yang membuat
            # "Reset" beneran ngefek: gerakan berikutnya dihitung dari sini.
            reference_q = self.tracking_reference.get(node_idx)
            if reference_q is not None:
                tracking_q = tracking_q * glm.inverse(reference_q)

            # Dead-zone + skala sensitivitas (terutama buat body: Hips/Spine/
            # Neck) — lihat config.TRACKING_DEADZONE_DEG / TRACKING_SENSITIVITY.
            # Deviasi kecil di bawah dead-zone dianggap noise dan diabaikan
            # (obat "geter-geter"); sisanya diskalakan supaya badan cuma
            # "serong sedikit" alih-alih ikut 1:1 seperti kepala.
            deadzone_deg = self.tracking_deadzone_deg.get(bone_name, 0.0)
            sensitivity = self.tracking_sensitivity.get(bone_name, 1.0)
            if deadzone_deg > 0.0 or sensitivity < 1.0:
                delta_angle_deg = glm.degrees(glm.angle(tracking_q))
                if delta_angle_deg < deadzone_deg:
                    tracking_q = glm.quat()
                elif sensitivity < 1.0:
                    tracking_q = glm.slerp(glm.quat(), tracking_q, sensitivity)

            # Safety limit anti-glitch, diukur dari posisi netral di atas
            # (config.MAX_ROTATION_LIMITS) — biar tulang gak "patah".
            limit_deg = self.rotation_limits.get(bone_name)
            if limit_deg is not None:
                tracking_q = clamp_quat_angle(tracking_q, limit_deg)

            final_q = tracking_q * base_q
            self.target_rotations[node_idx] = final_q
            self.current_rotations.setdefault(node_idx, final_q)

    def _update_smoothing(self, dt: float):
        if dt <= 0.0:
            dt = 1.0 / 60.0

        # Batas absolut berapa derajat boleh berubah FRAME INI, terlepas dari
        # faktor smoothing di atas. Ini yang menjamin gerakan tetap mulus
        # walau target melompat jauh dalam satu frame (kepala gerak sangat
        # cepat, atau tracking jitter/mispredict) — tidak ada lagi "teleport".
        max_step_deg = self.max_angular_speed * dt if self.max_angular_speed > 0 else None

        for node_idx, target_q in self.target_rotations.items():
            curr_q = self.current_rotations.get(node_idx, target_q)

            # Bone tertentu (biasanya body) punya smoothing speed sendiri
            # yang lebih "berat" — lihat config.BONE_SMOOTHING_SPEED.
            speed = self.bone_smoothing_speed.get(node_idx, self.smoothing_speed)
            factor = min(1.0, dt * speed)

            # Anti-flicker: paksa SLERP selalu ambil jalur rotasi terpendek.
            if glm.dot(curr_q, target_q) < 0.0:
                target_q = -target_q

            t = factor
            if max_step_deg is not None:
                angle_deg = glm.degrees(glm.angle(glm.inverse(curr_q) * target_q))
                if angle_deg > 1e-4:
                    max_t = max_step_deg / angle_deg
                    t = min(factor, max_t)

            self.current_rotations[node_idx] = glm.slerp(curr_q, target_q, t)

    # ─────────────────────────────
    # WORLD MATRICES
    # ─────────────────────────────
    def _world(self, node, parent_world, cache):
        delta = self.current_rotations.get(node.index)
        world = parent_world * node.local_matrix(delta)
        cache[node.index] = world
        for child in node.children:
            self._world(child, world, cache)

    def compute_joint_matrices(self, tracking_data: dict = None, dt: float = 0.016):
        if tracking_data:
            self.apply_tracking_data(tracking_data)

        self._update_smoothing(dt)

        cache = {}
        for root in self.roots:
            self._world(root, glm.mat4(1.0), cache)

        # Fisika objek sekunder — overwrite cache[node.index] utk node
        # rambut/rok/bust/hood, in-place, di atas hasil rigid traversal.
        self.spring_bones.update(dt, cache)

        result = {}
        for skin_idx, skin in enumerate(self.skins):
            mats = []
            for j, node_idx in enumerate(skin["joints"]):
                world = cache.get(node_idx, glm.mat4(1.0))
                mats.append(world * skin["inverse_bind"][j])
            while len(mats) < MAX_JOINTS:
                mats.append(glm.mat4(1.0))
            result[skin_idx] = mats

        return result
