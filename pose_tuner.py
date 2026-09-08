import glm

import config

TUNABLE_BONES = config.TUNABLE_BONES

AXES = {
    "X": glm.vec3(1, 0, 0),
    "Y": glm.vec3(0, 1, 0),
    "Z": glm.vec3(0, 0, 1),
}

POSE_PRESETS = {
    1: {"leftUpperArm": {"Z": 70.0}, "rightUpperArm": {"Z": -70.0}},  # idle

    2: {  # tangan disilangin
        "leftUpperArm": {"Z": 70.0, "Y": -35.0},
        "rightUpperArm": {"Z": -70.0, "Y": 35.0},
        "leftLowerArm": {"Y": -100.0},
        "rightLowerArm": {"Y": 100.0},
    },

    3: {  # angkat 1 tangan (kanan)
        "rightUpperArm": {"Z": 150.0},
        "rightLowerArm": {"Y": -20.0},
    },

    4: {  # sedih / merenung
        "spine": {"X": 10.0},
        "head": {"X": 15.0},
        "leftUpperArm": {"Z": 60.0, "Y": -10.0},
        "rightUpperArm": {"Z": -60.0, "Y": 10.0},
    },

    5: {  # marah
        "chest": {"X": -5.0},
        "head": {"X": -5.0},
        "leftUpperArm": {"Z": 55.0, "Y": -15.0},
        "rightUpperArm": {"Z": -55.0, "Y": 15.0},
        "leftLowerArm": {"Y": -30.0},
        "rightLowerArm": {"Y": 30.0},
    },

    6: {  # ketawa
        "spine": {"X": -8.0},
        "head": {"X": -10.0},
        "leftUpperArm": {"Z": 65.0},
        "rightUpperArm": {"Z": -65.0},
    },
}


class PoseTuner:
    def __init__(self, pose_controller):
        self.pose = pose_controller
        self.slot = 1
        self.bone_idx = 0
        self.axis_name = "Z"
        self.step = 5.0
        self.current = {
            slot: {bone: dict(axes) for bone, axes in POSE_PRESETS.get(slot, {}).items()}
            for slot in range(1, 7)
        }
        self._apply()

    @property
    def bone_name(self):
        return TUNABLE_BONES[self.bone_idx]

    def select_slot(self, slot):
        self.slot = slot
        self._apply()
        print(f"[tuner] slot {slot} aktif | bone: {self.bone_name} | axis: {self.axis_name}")

    def cycle_bone(self, direction):
        self.bone_idx = (self.bone_idx + direction) % len(TUNABLE_BONES)
        cur = self.current[self.slot].get(self.bone_name, {})
        print(f"[tuner] bone: {self.bone_name} | axis: {self.axis_name} | nilai sekarang: {cur}")

    def set_axis(self, axis_name):
        self.axis_name = axis_name
        cur = self.current[self.slot].get(self.bone_name, {}).get(axis_name, 0.0)
        print(f"[tuner] axis: {axis_name} | nilai sekarang: {cur}")

    def nudge(self, direction):
        entry = self.current[self.slot].setdefault(self.bone_name, {"X": 0.0, "Y": 0.0, "Z": 0.0})
        entry[self.axis_name] = entry.get(self.axis_name, 0.0) + direction * self.step
        print(f"[tuner] {self.bone_name}.{self.axis_name} = {entry[self.axis_name]:.1f}")
        self._apply()

    def clear_bone(self):
        self.current[self.slot].pop(self.bone_name, None)
        print(f"[tuner] {self.bone_name} direset")
        self._apply()

    def clear_slot(self):
        self.current[self.slot].clear()
        print(f"[tuner] slot {self.slot} direset semua")
        self._apply()

    def _apply(self):
        self.pose.reset_pose()
        for bone, axes in self.current[self.slot].items():
            q = glm.quat()
            for axis_name, deg in axes.items():
                if deg == 0.0:
                    continue
                q = glm.angleAxis(glm.radians(deg), AXES[axis_name]) * q
            self.pose.set_bone_rotation(bone, q)

    def print_preset(self):
        entry = self.current[self.slot]
        print(f"\n# --- slot {self.slot} ---")
        print("{")
        for bone, axes in entry.items():
            parts = [f'"{ax}": {deg:.1f}' for ax, deg in axes.items() if deg != 0.0]
            if parts:
                print(f'    "{bone}": {{{", ".join(parts)}}},')
        print("}\n")


class PoseTunerController:
    """
    Jembatan keyboard <-> PoseTuner. Dipakai langsung dari VRMViewer supaya
    kalibrasi pose bisa dilakukan live di window viewer, tanpa restart.

    Kontrol (aktif hanya setelah menekan T):
      T            toggle mode kalibrasi (tracking live di-pause saat aktif)
      1-6          pilih preset slot
      , / .        pilih tulang sebelumnya / berikutnya
      X / Y / Z    pilih sumbu rotasi aktif
      - / =        kurangi / tambah sudut pada tulang+sumbu aktif
      C            hapus override tulang aktif di slot ini
      R            hapus semua override di slot ini
      ENTER        print preset slot saat ini ke terminal (buat disalin ke config.py)
    """

    HELP_TEXT = (
        "[tuner] Mode kalibrasi ON — tracking live dipause.\n"
        "        1-6 pilih slot | , . pilih tulang | X Y Z pilih sumbu\n"
        "        - = nudge sudut | C hapus tulang | R hapus slot | ENTER print preset"
    )

    def __init__(self, pose_controller):
        self.tuner = PoseTuner(pose_controller)
        self.enabled = False

    def on_key_event(self, key, action, modifiers, keys):
        if action != keys.ACTION_PRESS:
            return

        if key == keys.T:
            self.enabled = not self.enabled
            print(self.HELP_TEXT if self.enabled else "[tuner] Mode kalibrasi OFF — tracking live aktif lagi.")
            return

        if not self.enabled:
            return

        slot_keys = {
            keys.NUMBER_1: 1, keys.NUMBER_2: 2, keys.NUMBER_3: 3,
            keys.NUMBER_4: 4, keys.NUMBER_5: 5, keys.NUMBER_6: 6,
        }
        axis_keys = {keys.X: "X", keys.Y: "Y", keys.Z: "Z"}

        if key in slot_keys:
            self.tuner.select_slot(slot_keys[key])
        elif key in axis_keys:
            self.tuner.set_axis(axis_keys[key])
        elif key == keys.COMMA:
            self.tuner.cycle_bone(-1)
        elif key == keys.PERIOD:
            self.tuner.cycle_bone(1)
        elif key == keys.MINUS:
            self.tuner.nudge(-1)
        elif key == keys.EQUAL:
            self.tuner.nudge(1)
        elif key == keys.C:
            self.tuner.clear_bone()
        elif key == keys.R:
            self.tuner.clear_slot()
        elif key == keys.ENTER:
            self.tuner.print_preset()