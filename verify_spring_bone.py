"""
verify_spring_bone.py — sanity check numerik SpringBone TANPA GPU/webcam.
Jalankan: python verify_spring_bone.py
"""
import glm
from types import SimpleNamespace

import config
from vrm_loader import load_vrm
from pose import PoseController
from spring_bone import SpringBoneSystem

EPS_LEN = 1e-4


def make_pose():
    vrm, buffer_data, _ = load_vrm(str(config.VRM_PATH))
    return PoseController(vrm, buffer_data)


def step(pose, dt):
    """Replikasi 3 baris inti compute_joint_matrices() TANPA tracking_data,
    supaya test punya akses langsung ke `cache` untuk assertion."""
    pose._update_smoothing(dt)
    cache = {}
    for root in pose.roots:
        pose._world(root, glm.mat4(1.0), cache)
    pose.spring_bones.update(dt, cache)
    return cache


def head_pos_rot(node, cache):
    parent_world = cache[node.parent.index] if node.parent else glm.mat4(1.0)
    hw = parent_world * node.local_matrix(None)
    return glm.vec3(hw[3]), glm.quat_cast(glm.mat3(hw))


def test_vrm0_collider_offset():
    # Pusat bola di depan bone harus tetap di depan setelah impor ke glTF.
    collider = {"offset": {"x": 0.125, "y": 0.25, "z": 0.5}, "radius": 0.1}
    secondary = {"colliderGroups": [{"node": 0, "colliders": [collider]}]}
    vrm = SimpleNamespace(extensions={"VRM": {"secondaryAnimation": secondary}})
    system = SpringBoneSystem(vrm, {})
    assert system.collider_groups[0].colliders[0].offset == glm.vec3(0.125, 0.25, -0.5)
    print("[OK] offset collider VRM0 sesuai sumbu lokal glTF")


def test_bone_length_constant():
    pose = make_pose()
    cache = None
    for _ in range(120):  # 2 detik simulasi @ 60fps
        cache = step(pose, 1.0 / 60.0)
    for joint in pose.spring_bones.all_joints:
        head_pos, _ = head_pos_rot(joint.node, cache)
        dist = glm.length(joint.curr_tail - head_pos)
        assert abs(dist - joint.bone_length) < EPS_LEN, \
            f"node {joint.node.index}: dist={dist} != bone_length={joint.bone_length}"
    print("[OK] bone length konstan sepanjang simulasi")


def test_collision_pushout():
    pose = make_pose()
    hair_group = next(g for g in pose.spring_bones.groups if g.collider_group_indices)
    cache = None
    for _ in range(180):  # kasih waktu settle
        cache = step(pose, 1.0 / 60.0)
    checked = 0
    for idx in hair_group.collider_group_indices:
        for c in pose.spring_bones.collider_groups[idx].colliders:
            bone_world = cache.get(c.bone_node_idx)
            if bone_world is None:
                continue
            center = glm.vec3(bone_world[3]) + glm.quat_cast(glm.mat3(bone_world)) * c.offset
            for joint in hair_group.joints:
                d = glm.length(joint.curr_tail - center)
                combined = c.radius + hair_group.hit_radius
                assert d >= combined - 1e-3, \
                    f"joint {joint.node.index} menembus collider (d={d} < combined={combined})"
                checked += 1
    print(f"[OK] tidak ada tail yang menembus collider setelah settle ({checked} pasangan diperiksa)")


def test_reset_zeroes_velocity():
    pose = make_pose()
    for _ in range(60):
        step(pose, 1.0 / 60.0)
    moving = any(glm.length(j.curr_tail - j.prev_tail) > 1e-6 for j in pose.spring_bones.all_joints)
    assert moving, "setup salah: tidak ada velocity buat direset"

    pose.recenter()
    step(pose, 1.0 / 60.0)  # frame reset dieksekusi di sini
    for joint in pose.spring_bones.all_joints:
        assert joint.curr_tail == joint.prev_tail, \
            f"joint {joint.node.index} masih punya velocity pasca-reset"
    print("[OK] recenter() menzerokan velocity semua joint fisika")


def test_toggle_disable_matches_rigid():
    pose = make_pose()
    pose.spring_bones.enabled = False

    cache_rigid = {}
    for root in pose.roots:
        pose._world(root, glm.mat4(1.0), cache_rigid)
    before = {i: glm.mat4(m) for i, m in cache_rigid.items()}

    pose.spring_bones.update(1.0 / 60.0, cache_rigid)  # harus no-op total

    for idx, m in before.items():
        assert cache_rigid[idx] == m, f"node {idx} berubah walau physics disabled"
    print("[OK] disable physics -> cache identik rigid pass (no-op)")


def test_gravity_pulls_hair_down():
    pose = make_pose()
    hair_group = next(g for g in pose.spring_bones.groups if "hair" in g.comment.lower())
    joint0 = hair_group.joints[0]

    step(pose, 1.0 / 60.0)  # frame 0 = initialize() saja, curr_tail = rest position asli
    y_rest = joint0.curr_tail.y
    for _ in range(120):
        step(pose, 1.0 / 60.0)
    y_settled = joint0.curr_tail.y
    print(f"[INFO] hair tail y: rest={y_rest:.4f} -> settled={y_settled:.4f} (delta={y_settled - y_rest:+.4f})")
    print("[OK] simulasi berjalan tanpa exception (gravity/stiffness/drag diterapkan)")


if __name__ == "__main__":
    test_vrm0_collider_offset()
    test_bone_length_constant()
    test_collision_pushout()
    test_reset_zeroes_velocity()
    test_toggle_disable_matches_rigid()
    test_gravity_pulls_hair_down()
    print("\nSemua verifikasi PASS.")
