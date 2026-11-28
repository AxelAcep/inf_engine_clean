"""Verifikasi respons mata tanpa webcam atau GPU."""
from eye_motion import EyeMotion


def test_eye_motion():
    eyes = EyeMotion()
    noisy = {"is_face_tracking": True, "blendshapes": {"eyeBlinkLeft": 0.03}}
    assert not any(eyes.update(noisy, 1 / 60).values())

    tracking = {"is_face_tracking": True, "blendshapes": {
        "eyeBlinkLeft": 1.0, "eyeLookUpLeft": 1.0,
        "eyeLookOutRight": 0.9, "eyeLookInRight": 0.2,
    }}
    weights = eyes.update(tracking, 1 / 60)
    assert 0 < weights["eyeBlinkLeft"] < 1
    assert weights["eyeBlinkRight"] == weights["eyeLookUpLeft"] == 0
    assert weights["eyeLookOutRight"] > 0 and weights["eyeLookInRight"] == 0

    # Snapshot lama bisa masih berisi skor saat flag sudah kedaluwarsa.
    tracking["is_face_tracking"] = False
    for _ in range(30):
        weights = eyes.update(tracking, 1 / 60)
    assert max(weights.values()) < 0.001


if __name__ == "__main__":
    test_eye_motion()
    print("[OK] kedip independen, arah pandang dan kembali ke netral")
