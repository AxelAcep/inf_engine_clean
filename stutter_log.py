"""Log CSV per frame untuk membandingkan pacing render dengan sampel tracking."""
import csv
from datetime import datetime
from math import atan2, degrees

import glm


class StutterLog:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.path = directory / f"stutter-{stamp}.csv"
        self.file = self.path.open("x", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow((
            "elapsed_s", "prev_frame_ms", "setup_tracking_ms", "pose_physics_ms",
            "eye_rules_ms", "render_submit_ms", "face_sample_ms", "pose_sample_ms",
            "face_age_ms", "pose_age_ms", "face_active", "pose_active", "tuner",
            "head_target_step_deg", "head_output_step_deg", "blink_left", "blink_right", "marker",
        ))
        self.previous = {}
        self.marked = False
        self.last_flush = 0
        print(f"[log] {self.path} (tekan M saat terasa stutter)", flush=True)

    def rotation_step(self, name, rotation):
        previous = self.previous.get(name)
        self.previous[name] = rotation
        if rotation is None or previous is None:
            return ""
        relative = glm.inverse(previous) * rotation
        return round(degrees(2 * atan2(glm.length(glm.vec3(relative.x, relative.y, relative.z)),
                                      abs(relative.w))), 4)

    def record(self, elapsed, frame_dt, ticks, tracking, target, output, eyes, tuner):
        stages = [round((end - start) / 1e6, 3) for start, end in zip(ticks, ticks[1:])]
        self.writer.writerow((
            round(elapsed, 5), round(frame_dt * 1000, 3), *stages,
            tracking["face_sample_ms"], tracking["pose_sample_ms"],
            tracking["face_age_ms"], tracking["pose_age_ms"],
            int(tracking["is_face_tracking"]), int(tracking["is_pose_tracking"]), int(tuner),
            self.rotation_step("target", target), self.rotation_step("output", output),
            round(eyes["eyeBlinkLeft"], 4), round(eyes["eyeBlinkRight"], 4), int(self.marked),
        ))
        # Buffer baris antar-frame agar log tidak memaksa I/O setiap render.
        if int(elapsed) > self.last_flush or self.marked:
            self.file.flush()
            self.last_flush = int(elapsed)
        self.marked = False
