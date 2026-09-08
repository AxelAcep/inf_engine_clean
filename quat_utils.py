"""
Kumpulan helper math quaternion yang dipakai bersama oleh modul tracking
(modelmonitorv2.py) dan modul pose (pose.py).

Sebelumnya fungsi-fungsi ini terduplikasi di tracking_engine.py DAN
modelmonitorv2.py dengan implementasi identik — sekarang satu sumber saja.
"""
import numpy as np
import glm


def mat4_to_quat_xyzw(m) -> tuple:
    """3x3 atau 4x4 rotation matrix -> quaternion (x, y, z, w)."""
    r = np.array(m)[:3, :3]
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return (float(x), float(y), float(z), float(w))


def quat_from_basis(forward, up) -> tuple:
    """Bangun quaternion (x, y, z, w) dari vektor forward/up (right-handed)."""
    f = forward / (np.linalg.norm(forward) + 1e-8)
    r = np.cross(up, f)
    r = r / (np.linalg.norm(r) + 1e-8)
    u = np.cross(f, r)
    rot = np.stack([r, u, f], axis=1)  # kolom = basis vectors
    return mat4_to_quat_xyzw(rot)


def euler_to_quat(pitch_deg: float, yaw_deg: float, roll_deg: float) -> glm.quat:
    """Pitch(X)/Yaw(Y)/Roll(Z) dalam derajat -> glm.quat, Euler order Y-X-Z."""
    p, y, r = glm.radians(pitch_deg), glm.radians(yaw_deg), glm.radians(roll_deg)
    q_x = glm.angleAxis(p, glm.vec3(1, 0, 0))
    q_y = glm.angleAxis(y, glm.vec3(0, 1, 0))
    q_z = glm.angleAxis(r, glm.vec3(0, 0, 1))
    return q_y * q_x * q_z


def quat_from_to(v_from, v_to) -> glm.quat:
    """
    Quaternion rotasi TERPENDEK yang memetakan v_from -> v_to (kedua vector
    di-normalize dulu). Dipakai SpringBoneSystem buat menghitung delta swing
    lokal dari boneAxis rest ke arah tail hasil simulasi fisika.
    """
    f = glm.normalize(v_from)
    t = glm.normalize(v_to)
    d = glm.dot(f, t)

    if d >= 1.0 - 1e-6:
        return glm.quat()  # sudah searah, tidak ada rotasi

    if d <= -1.0 + 1e-6:
        # Kasus degenerate 180 derajat: f dan t berlawanan arah persis,
        # cross product jadi nol/tak stabil -> cari axis ortogonal manual.
        axis = glm.cross(glm.vec3(1.0, 0.0, 0.0), f)
        if glm.length(axis) < 1e-6:
            axis = glm.cross(glm.vec3(0.0, 1.0, 0.0), f)
        axis = glm.normalize(axis)
        return glm.angleAxis(glm.pi(), axis)

    axis = glm.cross(f, t)
    s = glm.sqrt((1.0 + d) * 2.0)
    inv_s = 1.0 / s
    return glm.quat(s * 0.5, axis.x * inv_s, axis.y * inv_s, axis.z * inv_s)


def clamp_quat_angle(q: glm.quat, max_degrees: float) -> glm.quat:
    """
    Anti-glitch safety: kalau besar rotasi q melebihi max_degrees, skala turun
    ke max_degrees sambil menjaga sumbu rotasinya. Dipakai buat nyekek lonjakan
    hasil tracking yang gak realistis (jitter/mispredict) biar model gak
    "patah" tiba-tiba.
    """
    if max_degrees <= 0:
        return q
    angle_deg = glm.degrees(glm.angle(q))
    # glm.angle() selalu balikin 0..180, tapi quat bisa direpresentasikan
    # ganda (q dan -q sama secara rotasi) — itu gapapa untuk perbandingan ini.
    if angle_deg <= max_degrees:
        return q
    axis = glm.axis(q)
    return glm.angleAxis(glm.radians(max_degrees), axis)
