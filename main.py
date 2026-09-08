import moderngl_window as mglw

import config
from vrm_loader import load_vrm
from renderer import VRMRenderer
from controller import InputController
from pose import PoseController
from pose_tuner import PoseTunerController
from modelmonitorv2 import FaceRecognitionEngine


class VRMViewer(mglw.WindowConfig):
    gl_version = (3, 3)
    title = config.WINDOW_TITLE
    window_size = config.WINDOW_SIZE
    aspect_ratio = config.ASPECT_RATIO

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.vrm, self.buffer_data, primitives = load_vrm(str(config.VRM_PATH))
        self.renderer = VRMRenderer(self.ctx, self.vrm, self.buffer_data, primitives)
        self.controller = InputController()
        self.pose = PoseController(self.vrm, self.buffer_data)

        # Live tuning tulang (tekan T di window buat toggle) — lihat
        # PoseTunerController di pose_tuner.py untuk daftar kontrolnya.
        self.tuner_input = PoseTunerController(self.pose)

        # Model face/pose recognition (in-process, lihat modelmonitorv2.py).
        self.tracker = FaceRecognitionEngine()
        self.tracker.start()

    def close(self):
        """Matikan thread kamera & tracker saat window ditutup."""
        if hasattr(self, "tracker"):
            self.tracker.stop()
        super().close()

    def on_key_event(self, key, action, modifiers):
        self.controller.on_key_event(key, action, modifiers, self.wnd.keys)
        self.tuner_input.on_key_event(key, action, modifiers, self.wnd.keys)

        # Tombol reset: paksa pose balik ke idle & jadikan orientasi tracking
        # sekarang sebagai acuan "lurus ke depan" yang baru.
        if action == self.wnd.keys.ACTION_PRESS and key == self.wnd.keys.SPACE:
            self.pose.recenter()
            print("[pose] Recenter — kepala/badan direset ke posisi idle.")

    def on_mouse_scroll_event(self, x_offset, y_offset):
        self.controller.on_mouse_scroll_event(x_offset, y_offset)

    def on_render(self, time, frame_time):
        self.controller.update(time, frame_time, self.wnd.keys)
        proj, view, model, mvp = self.controller.get_view_projection(self.aspect_ratio)
        self.ctx.clear(*config.BACKGROUND_COLOR)

        # Saat mode kalibrasi tulang aktif, tracking live dipause supaya
        # pose manual dari PoseTuner tidak langsung ketimpa lagi.
        tracking_data = None if self.tuner_input.enabled else self.tracker.get_latest_data()

        joint_matrices = self.pose.compute_joint_matrices(tracking_data, dt=frame_time)
        self.renderer.render(mvp, model, joint_matrices)


if __name__ == "__main__":
    mglw.run_window_config(VRMViewer)
