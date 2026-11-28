"""
spring_bone.py — VRM0.x SpringBone physics (secondaryAnimation) untuk objek
sekunder (rambut, rok, bust, tali hoodie/hood). Referensi algoritma: UniVRM
VRMSpringBone.cs (Verlet-style, per-joint, root -> tip per chain).

Integrasi kunci: hasil fisika ditulis sebagai pose_delta LOKAL lewat
Node.local_matrix(q_swing) — PERSIS mekanisme yang sudah dipakai bone
humanoid di pose.py, jadi tidak ada jalur world-matrix baru yang terpisah.

Scope v1 (lihat juga config.py):
  - Semua boneGroups di file VRM yang dites punya center=0 (world-space)
    -> TIDAK ada dukungan center-relative-frame. Kalau nanti ganti VRM lain
    yang bone group-nya pakai center != 0, ini limitation yang harus direvisit.
  - Tidak ada floor collision (VRM tidak mendefinisikan ini secara default).
"""
import glm

import config
from quat_utils import quat_from_to


class Collider:
    __slots__ = ("bone_node_idx", "offset", "radius")

    def __init__(self, bone_node_idx, offset, radius):
        self.bone_node_idx = bone_node_idx  # node index humanoid tempat collider nempel
        self.offset = offset                # glm.vec3, lokal ke bone_node_idx
        self.radius = radius


class ColliderGroup:
    __slots__ = ("colliders",)

    def __init__(self, colliders):
        self.colliders = colliders  # list[Collider]


class SpringJoint:
    """Satu ruas (node) dalam satu chain fisika + state Verlet-nya."""
    __slots__ = ("node", "bone_axis", "bone_length", "prev_tail", "curr_tail", "group")

    def __init__(self, node, bone_axis, bone_length, group):
        self.node = node               # pose.Node — instance SAMA dengan punya PoseController
        self.bone_axis = bone_axis     # glm.vec3 unit, frame lokal node ini
        self.bone_length = bone_length  # float, world-space rest length ke "tail"
        self.prev_tail = glm.vec3(0.0)  # WORLD space
        self.curr_tail = glm.vec3(0.0)  # WORLD space
        self.group = group             # back-ref: parameter fisika (stiffness/gravity/drag/collider)


class SpringBoneGroup:
    """Satu entri secondaryAnimation.boneGroups (bisa berisi banyak chain/strand)."""
    __slots__ = ("comment", "stiffness", "gravity_power", "gravity_dir",
                 "drag_force", "hit_radius", "collider_group_indices", "joints")

    def __init__(self, comment, stiffness, gravity_power, gravity_dir,
                 drag_force, hit_radius, collider_group_indices):
        self.comment = comment
        self.stiffness = stiffness
        self.gravity_power = gravity_power
        self.gravity_dir = gravity_dir
        self.drag_force = drag_force
        self.hit_radius = hit_radius
        self.collider_group_indices = collider_group_indices  # list[int] -> index ke SpringBoneSystem.collider_groups
        self.joints = []  # list[SpringJoint], urutan PRE-ORDER (root dulu, descendant sesudahnya) — WAJIB


class SpringBoneSystem:
    def __init__(self, vrm, nodes: dict):
        """
        nodes: dict[int, pose.Node] — HARUS instance yang SAMA dengan
        PoseController.nodes (bukan rebuild tree baru), supaya index yang
        dipakai di sini konsisten dengan cache yang ditulis _world().
        """
        self.nodes = nodes
        self.enabled = config.ENABLE_SPRING_BONE_PHYSICS
        self._initialized = False
        self._pending_reset = False

        vrm_ext = getattr(vrm, "extensions", {})
        vrm_ext = vrm_ext if isinstance(vrm_ext, dict) else {}
        vrm_block = vrm_ext.get("VRM", {})
        sec_anim = vrm_block.get("secondaryAnimation", {}) if isinstance(vrm_block, dict) else {}

        self.collider_groups = self._parse_collider_groups(sec_anim.get("colliderGroups", []) or [])
        self.groups = self._parse_bone_groups(sec_anim.get("boneGroups", []) or [])
        self.all_joints = [j for g in self.groups for j in g.joints]

    # ─────────────────────────────
    # PARSING
    # ─────────────────────────────
    @staticmethod
    def _vec3_from_dict(d, default=(0.0, 0.0, 0.0)):
        # gravityDir & collider offset di VRM0 diserialisasi sebagai dict
        # {"x":.., "y":.., "z":..} oleh pygltflib, BUKAN list [x,y,z].
        if not d:
            return glm.vec3(*default)
        return glm.vec3(float(d.get("x", 0.0)), float(d.get("y", 0.0)), float(d.get("z", 0.0)))

    def _parse_collider_groups(self, raw_groups):
        result = []
        for cg in raw_groups:
            node_idx = cg.get("node")
            colliders = []
            for c in (cg.get("colliders", []) or []):
                offset = self._vec3_from_dict(c.get("offset"))
                # Offset collider VRM0 memakai sumbu Z terbalik dari node glTF.
                # Konversi di sini sebelum pusat bola dihitung di world space.
                offset.z = -offset.z
                colliders.append(Collider(node_idx, offset, float(c.get("radius", 0.01))))
            result.append(ColliderGroup(colliders))
        return result

    def _parse_bone_groups(self, raw_groups):
        groups = []
        for g in raw_groups:
            group = SpringBoneGroup(
                comment=g.get("comment", ""),
                stiffness=float(g.get("stiffiness", 1.0)),  # nama field VRM0 memang typo "stiffiness"
                gravity_power=float(g.get("gravityPower", 0.0)),
                gravity_dir=self._vec3_from_dict(g.get("gravityDir"), default=(0.0, -1.0, 0.0)),
                drag_force=float(g.get("dragForce", 0.4)),
                hit_radius=float(g.get("hitRadius", 0.0)),
                collider_group_indices=list(g.get("colliderGroups", []) or []),
            )
            for root_idx in (g.get("bones", []) or []):
                root_node = self.nodes.get(root_idx)
                if root_node is not None:
                    self._build_chain(root_node, group)
            groups.append(group)
        return groups

    def _build_chain(self, node, group):
        """
        DFS pre-order: bikin SpringJoint utk `node`, lalu recurse ke
        node.children. Chain fisika VRM biasanya linear (0/1 child per node);
        kalau ada percabangan, tiap cabang tetap diproses independen —
        boneAxis/boneLength milik `node` sendiri diambil dari children[0].
        """
        if node.children:
            child = node.children[0]
            axis_local = child.translation  # sudah glm.vec3 (lihat pose.Node._build_node_tree)
            length = glm.length(axis_local)
            bone_axis = axis_local / length if length > 1e-6 else glm.vec3(0.0, -1.0, 0.0)
        else:
            # Leaf: tidak ada child -> pakai offset node ITU SENDIRI dari
            # parent-nya (node.translation) sebagai arah/panjang virtual.
            # Valid selama node fisika berotasi identity di rest pose (arah
            # vektor sama di frame lokal node vs frame parent).
            axis_local = node.translation
            length = glm.length(axis_local)
            if length < 1e-6:
                length = config.SPRING_BONE_MIN_TAIL_LENGTH
                bone_axis = glm.vec3(0.0, -1.0, 0.0)
            else:
                bone_axis = axis_local / length

        joint = SpringJoint(node, bone_axis, length, group)
        group.joints.append(joint)
        for child in node.children:
            self._build_chain(child, group)

    # ─────────────────────────────
    # RESET / INIT
    # ─────────────────────────────
    def initialize(self, rest_cache: dict):
        """
        Set prevTail = currTail = posisi tail REST untuk semua joint, dari
        cache world matrix yang mencerminkan pose SEKARANG tapi belum
        disentuh fisika (rigid pass biasa). Ini yang mencegah "jatuh
        mendadak" di frame pertama ATAU tepat sesudah recenter().
        """
        for joint in self.all_joints:
            world = rest_cache.get(joint.node.index, glm.mat4(1.0))
            head_pos = glm.vec3(world[3])
            head_rot = glm.quat_cast(glm.mat3(world))
            tail = head_pos + head_rot * (joint.bone_axis * joint.bone_length)
            joint.curr_tail = tail
            joint.prev_tail = tail
        self._initialized = True
        self._pending_reset = False

    def request_reset(self):
        """
        Dipanggil dari PoseController.recenter(). Reset SEBENARNYA baru
        dieksekusi di awal update() panggilan berikutnya (butuh cache world
        matrix pasca-recenter, yang cuma tersedia setelah rigid _world()
        jalan lagi).
        """
        self._pending_reset = True

    # ─────────────────────────────
    # SIMULASI
    # ─────────────────────────────
    def update(self, dt: float, cache: dict):
        """
        Mutate `cache` in-place: overwrite cache[node.index] utk semua node
        fisika dengan world matrix hasil simulasi. `cache` HARUS sudah berisi
        hasil rigid _world() pass untuk SELURUH tree frame ini (termasuk
        node fisika — dipakai sebagai rest reference).
        """
        if not self.enabled:
            return

        if not self._initialized or self._pending_reset:
            self.initialize(cache)
            return  # frame ini cuma inisialisasi/reset — skip simulasi (velocity = 0)

        dt = config.SPRING_BONE_MAX_DT if dt <= 0.0 else min(dt, config.SPRING_BONE_MAX_DT)

        # Posisi world semua collider, SEKALI per frame (collider nempel ke
        # humanoid bone yang rigid/final, tidak overlap node fisika).
        collider_world = []
        for cg in self.collider_groups:
            centers = []
            for c in cg.colliders:
                bone_world = cache.get(c.bone_node_idx)
                if bone_world is None:
                    continue
                center = glm.vec3(bone_world[3]) + glm.quat_cast(glm.mat3(bone_world)) * c.offset
                centers.append((center, c.radius))
            collider_world.append(centers)

        for group in self.groups:
            active_colliders = []
            for idx in group.collider_group_indices:
                if 0 <= idx < len(collider_world):
                    active_colliders.extend(collider_world[idx])

            stiffness = group.stiffness * config.SPRING_BONE_STIFFNESS_SCALE
            gravity_term = group.gravity_dir * (group.gravity_power * config.SPRING_BONE_GRAVITY_SCALE) * dt
            drag = max(0.0, min(1.0, group.drag_force))

            for joint in group.joints:
                node = joint.node
                parent = node.parent
                # PENTING: baca cache[parent.index] APA ADANYA sekarang, BUKAN
                # cache rigid awal — kalau parent adalah node fisika yang
                # sudah diproses lebih dulu di list ini (pre-order), cache
                # sudah berisi world matrix BARU hasil fisika parent. Ini
                # yang membuat propagasi chain root->tip benar dalam frame
                # yang sama.
                parent_world = cache[parent.index] if parent is not None else glm.mat4(1.0)

                # Rest/rigid transform node INI SENDIRI (self.rotation murni,
                # node fisika tidak pernah punya entry di current_rotations).
                head_world = parent_world * node.local_matrix(None)
                head_pos = glm.vec3(head_world[3])
                head_rot = glm.quat_cast(glm.mat3(head_world))

                target_dir = head_rot * joint.bone_axis
                delta = (joint.curr_tail - joint.prev_tail) * (1.0 - drag)
                next_tail = joint.curr_tail + delta + target_dir * stiffness * dt + gravity_term

                next_tail = self._constrain_length(next_tail, head_pos, joint.bone_length)

                for center, radius in active_colliders:
                    combined = radius + group.hit_radius
                    to_tail = next_tail - center
                    d = glm.length(to_tail)
                    if 0.0 < d < combined:
                        next_tail = center + (to_tail / d) * combined
                        next_tail = self._constrain_length(next_tail, head_pos, joint.bone_length)

                joint.prev_tail = joint.curr_tail
                joint.curr_tail = next_tail

                to_local = glm.inverse(head_rot) * glm.normalize(next_tail - head_pos)
                q_swing = quat_from_to(joint.bone_axis, to_local)

                cache[node.index] = parent_world * node.local_matrix(q_swing)

    @staticmethod
    def _constrain_length(tail, head_pos, length):
        offset = tail - head_pos
        dist = glm.length(offset)
        if dist > 1e-6:
            return head_pos + offset * (length / dist)
        return head_pos  # degenerate, jaga-jaga aja
