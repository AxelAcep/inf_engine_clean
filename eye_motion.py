"""Aturan kedip dan arah pandang untuk blendshape mata Alice."""
import math

import config

SIDES = ("Left", "Right")
EYE_CHANNELS = tuple(prefix + side for prefix in (
    "eyeBlink", "eyeLookIn", "eyeLookOut", "eyeLookUp", "eyeLookDown",
) for side in SIDES)


def _response(score, floor):
    # Buang noise di sekitar netral lalu naikkan bobot tanpa loncatan.
    t = max(0.0, min(1.0, (score - floor) / (1.0 - floor)))
    return t * t * (3.0 - 2.0 * t)


class EyeMotion:
    def __init__(self):
        self.weights = dict.fromkeys(EYE_CHANNELS, 0.0)

    def update(self, tracking, dt):
        scores = tracking.get("blendshapes", {}) if tracking and tracking.get("is_face_tracking") else {}
        for side in SIDES:
            blink_key = "eyeBlink" + side
            blink = _response(scores.get(blink_key, 0.0), config.EYE_BLINK_FLOOR)
            self._follow(blink_key, blink, config.EYE_BLINK_SPEED, dt)
            for positive, negative in (("eyeLookOut", "eyeLookIn"), ("eyeLookUp", "eyeLookDown")):
                pos, neg = positive + side, negative + side
                axis = scores.get(pos, 0.0) - scores.get(neg, 0.0)
                for key, value in ((pos, axis), (neg, -axis)):
                    target = _response(value, config.EYE_GAZE_FLOOR) * (1.0 - blink)
                    self._follow(key, target, config.EYE_GAZE_SPEED, dt)
        return self.weights

    def _follow(self, key, target, speed, dt):
        alpha = -math.expm1(-speed * max(0.0, dt))
        self.weights[key] += (target - self.weights[key]) * alpha
