import glm

class InputController:
    def __init__(self):
        self.camera_yaw = 0.0
        self.camera_pitch = 0.0
        self.camera_distance = 2.5
        self.camera_target = glm.vec3(0, 1.0, 0)
        self.model_position = glm.vec3(0.0, 0.0, 0.0)
        self.keys_pressed = set()
        self.pan_mode = False

    def on_key_event(self, key, action, modifiers, keys):
        if action == keys.ACTION_PRESS:
            # toggle pan mode dengan tombol P (sebelumnya Q)
            if key == keys.P:
                self.pan_mode = not self.pan_mode
                print(f"Mode: {'Camera Pan' if self.pan_mode else 'Character'}")
            else:
                self.keys_pressed.add(key)
        elif action == keys.ACTION_RELEASE:
            if key != keys.P:
                self.keys_pressed.discard(key)

    def on_mouse_scroll_event(self, x_offset, y_offset):
        self.camera_distance -= y_offset * 0.2
        self.camera_distance = max(0.5, min(10.0, self.camera_distance))

    def update(self, time, frame_time, keys):
        speed = 60.0 * frame_time      # untuk rotasi
        move_speed = 1.0 * frame_time  # untuk translasi

        if self.pan_mode:
            # Pan mode: gerakkan camera target (X, Y)
            if keys.S in self.keys_pressed:
                self.camera_target.y += move_speed
            if keys.W in self.keys_pressed:
                self.camera_target.y -= move_speed
            if keys.A in self.keys_pressed:
                self.camera_target.x -= move_speed
            if keys.D in self.keys_pressed:
                self.camera_target.x += move_speed
        else:
            # Character mode: gerakkan model di 3 sumbu
            # Maju / mundur (Z)
            if keys.W in self.keys_pressed:
                self.model_position.z -= move_speed
            if keys.S in self.keys_pressed:
                self.model_position.z += move_speed
            # Kiri / kanan (X)
            if keys.A in self.keys_pressed:
                self.model_position.x -= move_speed
            if keys.D in self.keys_pressed:
                self.model_position.x += move_speed
            # Naik / turun (Y) dengan Q / E
            if keys.Q in self.keys_pressed:
                self.model_position.y += move_speed
            if keys.E in self.keys_pressed:
                self.model_position.y -= move_speed

        # Rotasi kamera tetap dengan panah
        if keys.LEFT in self.keys_pressed:
            self.camera_yaw -= speed
        if keys.RIGHT in self.keys_pressed:
            self.camera_yaw += speed
        if keys.UP in self.keys_pressed:
            self.camera_pitch -= speed
        if keys.DOWN in self.keys_pressed:
            self.camera_pitch += speed
        self.camera_pitch = max(-89.0, min(89.0, self.camera_pitch))

    def get_view_projection(self, aspect_ratio):
        yaw = glm.radians(self.camera_yaw)
        pitch = glm.radians(self.camera_pitch)
        cam_x = self.camera_distance * glm.cos(pitch) * glm.sin(yaw)
        cam_y = self.camera_distance * glm.sin(pitch) + self.camera_target.y
        cam_z = self.camera_distance * glm.cos(pitch) * glm.cos(yaw)

        proj = glm.perspective(glm.radians(45.0), aspect_ratio, 0.01, 100.0)
        view = glm.lookAt(
            glm.vec3(cam_x, cam_y, cam_z),
            self.camera_target,
            glm.vec3(0, 1, 0)
        )
        model = glm.translate(glm.mat4(1.0), self.model_position)
        mvp = proj * view * model
        return proj, view, model, mvp