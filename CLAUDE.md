# inf_engine — VTuber VRM viewer engine

## Apa ini

VRM viewer + tracking + physics custom buatan sendiri, **BUKAN** pakai
UniVRM/three-vrm/VSeeFace — parsing glTF binary, skinning, shader MToon,
tracking wajah/badan, dan spring-bone physics semuanya ditulis manual di
Python (moderngl untuk GL, PyGLM untuk math, pygltflib untuk parsing VRM,
MediaPipe Tasks buat face+pose landmark).

Tujuan besar project: VTuber studio app — bagian yang sedang dikerjakan
sekarang cuma "tampilkan karakter VRM + gerakin pakai tracking wajah/badan +
fisika rambut/rok" sebagai fondasi awal. Fetch ke model face-recognition
sendiri, kalibrasi background, dan fitur studio lain masih di depan.

**Folder ini (`inf_engine_clean`) adalah hasil bersih-bersih dari
`inf_engine`** (folder lama, masih ada tapi jangan dijadiin acuan lagi —
punya file mati/duplikat). Semua logic di sini identik, cuma dirapihin.
Lihat `README.md` buat cara jalanin & kontrol keyboard.

## Cara kerja tiap frame (urutan penting, baca ini sebelum ubah `pose.py`)

`main.py` → `VRMViewer.on_render()` tiap frame:

1. `FaceRecognitionEngine.get_latest_data()` (`modelmonitorv2.py`) — ambil
   snapshot thread-safe hasil tracking terbaru (blendshapes + quaternion
   bone Head/Hips/Spine/Neck + flag `is_face_tracking`/`is_pose_tracking`).
   Tracking-nya sendiri jalan di **background thread terpisah**
   (`_worker_loop`), gak nge-block render loop.
2. `PoseController.compute_joint_matrices(tracking_data, dt)` (`pose.py`):
   a. `apply_tracking_data()` — isi `target_rotations` bone humanoid yang
      di-track. Kalau `is_*_tracking` False, bone itu JATUH BALIK ke pose
      kalibrasi (`base_offsets`), bukan dipaksa pakai data placeholder.
      Delta tracking dihitung RELATIF ke `tracking_reference` (hasil
      `recenter()`/auto-recenter), lalu di-dead-zone + di-skala sensitivitas
      + di-clamp ke `MAX_ROTATION_LIMITS`.
   b. `_update_smoothing(dt)` — slerp per-bone (`BONE_SMOOTHING_SPEED`)
      DIGABUNG slew-rate limiter (`MAX_ANGULAR_SPEED_DEG`) biar gerakan
      cepat/melompat tetap kelihatan mulus, gak "teleport".
   c. `_world()` — traversal rekursif SEMUA node (bukan cuma humanoid),
      hasilnya `cache[node_idx]` = world matrix. Node fisika (rambut dkk)
      di pass ini masih dihitung RIGID (rest rotation murni).
   d. `SpringBoneSystem.update(dt, cache)` (`spring_bone.py`) — overwrite
      `cache[node_idx]` node fisika (65 node: rambut/rok/bust/hood) pakai
      hasil simulasi Verlet (stiffness+gravity+drag+collision), root→tip
      per chain, in-place di `cache` yang sama.
   e. Build skin matrices dari `cache` final → dikirim ke GPU.
3. `renderer.py` render dengan shader MToon custom.

**Kunci integrasi fisika**: `Node.local_matrix(pose_delta)` (di `pose.py`)
dipakai SAMA PERSIS baik buat bone humanoid (tracking) maupun node fisika
(spring bone) — gak ada jalur world-matrix terpisah. Kalau nambah sistem
gerakan baru, ikuti pola ini (`pose_delta` = quaternion lokal, otomatis
di-compose `self.rotation * pose_delta`).

## File-by-file

| File | Isi |
|---|---|
| `config.py` | **SATU-SATUNYA tempat konstanta/kalibrasi.** Path (VRM, model MediaPipe), window, kamera, `BONE_CALIBRATION` (offset idle per-bone), `MAX_ROTATION_LIMITS`, `TRACKING_SENSITIVITY`/`TRACKING_DEADZONE_DEG`/`BONE_SMOOTHING_SPEED` (khusus body), `MAX_ANGULAR_SPEED_DEG`, `ENABLE_SPRING_BONE_PHYSICS` + `SPRING_BONE_*`. Jangan hardcode angka di file lain — taruh di sini dengan komentar alasannya. |
| `main.py` | Entry point (`python main.py`). `VRMViewer(mglw.WindowConfig)`: load VRM, instantiate semua controller, key bindings (`SPACE`=recenter, `T`=tuner mode diteruskan ke `PoseTunerController`), render loop. |
| `vrm_loader.py` | Parsing file `.vrm` (glTF binary) via `pygltflib`. `load_vrm()` return `(vrm, buffer_data, primitives)` — `vrm` adalah object `GLTF2` MENTAH, semua extension (`vrm.extensions["VRM"][...]`) bisa diakses dari mana saja yang pegang `vrm`. Juga extract MToon material props (`get_mtoon_props`). |
| `pose.py` | **Otak app.** `Node`/`_build_node_tree` (pohon node dari SEMUA `vrm.nodes`, bukan cuma humanoid). `_build_humanoid_map` (baca `VRM.humanoid.humanBones`). `PoseController`: kalibrasi idle, tracking live (lihat urutan di atas), recenter, smoothing, world matrix traversal, instantiate `SpringBoneSystem`. |
| `spring_bone.py` | Fisika VRM0.x `secondaryAnimation` (rambut/rok/bust/hood). `SpringBoneSystem` parse boneGroups+colliderGroups dari `vrm.extensions`, `SpringJoint` per node (state Verlet `prevTail`/`currTail`), `update()` jalan root→tip per chain. Lihat `verify_spring_bone.py` buat contoh cara ngetes headless. |
| `quat_utils.py` | Math quaternion SHARED (dipakai `pose.py` + `modelmonitorv2.py` + `spring_bone.py`): `mat4_to_quat_xyzw`, `quat_from_basis`, `euler_to_quat`, `clamp_quat_angle`, `quat_from_to`. Kalau butuh operasi quaternion baru, taruh di sini, JANGAN duplikat di file lain. |
| `modelmonitorv2.py` | `FaceRecognitionEngine` — tracking wajah (MediaPipe Face Landmarker) + badan (Pose Landmarker) di background thread. `get_latest_data()` thread-safe. Output OSC/VMC ke app luar itu OPSIONAL (`config.VMC_OUTPUT_ENABLED`, default off) — jalur utama sekarang FETCH LANGSUNG in-process ke `pose.py`, bukan lewat network. |
| `renderer.py` | `VRMRenderer` — shader MToon custom (vertex+fragment inline), texture loading, skinning via `u_joint_matrices` uniform array, 3-pass alpha (OPAQUE/MASK/BLEND). |
| `controller.py` | `InputController` — kamera (yaw/pitch/distance/pan) + posisi model, keyboard WASD/QE/panah/scroll. Gak nyentuh pose/tracking. |
| `pose_tuner.py` | `PoseTuner` + `PoseTunerController` — kalibrasi bone LIVE di viewer (key `T`), preset pose per slot 1-6, nudge sudut per axis, `print_preset()` buat nyalin ke `config.BONE_CALIBRATION`. |
| `verify_spring_bone.py` | Test numerik headless (gak butuh GPU/webcam) buat `spring_bone.py`: panjang bone konstan, no collision penetration, reset menzerokan velocity, toggle disable = no-op. **Pola ini reusable** — `PoseController`/`SpringBoneSystem` 100% CPU (numpy/glm), bisa selalu ditest tanpa GL context. |

## Konvensi yang harus diikuti

- Konstanta/tuning → `config.py`, bukan hardcode. Komentar bahasa Indonesia
  yang jelasin ALASAN nilai itu (bukan cuma deskripsi).
- Math quaternion shared → `quat_utils.py`.
- Kalau nambah fitur yang butuh verifikasi numerik, tulis test headless
  gaya `verify_spring_bone.py` dulu sebelum percaya ke visual (GPU/webcam
  gak selalu available buat AI session yang bantu develop ini).
- Bone tracking pakai flag `is_face_tracking`/`is_pose_tracking` (bukan
  `None`-check biasa) buat nentuin kapan fallback ke idle — jangan hilangin
  pola ini kalau refactor `apply_tracking_data`.

## Yang PERLU dikerjain (urutan prioritas yang disepakati)

1. **Bug: `cv2.imshow()`/`cv2.waitKey()` di `modelmonitorv2.py` (`_worker_loop`,
   dipanggil dari `_draw_debug_frame` saat `config.DEBUG_SHOW_CAMERA_WINDOW=True`
   atau run `python modelmonitorv2.py` standalone) dipanggil dari BACKGROUND
   THREAD.** OpenCV HighGUI gak thread-safe buat ini — penyebab kenapa
   `python modelmonitorv2.py` standalone kerasa lag dibanding versi lama
   (skrip sekali-jalan single-thread). Fix: pisah capture+detect (thread)
   dari imshow/waitKey (harus di main thread). **Belum mempengaruhi
   `main.py` app utama** selama debug window default off — tapi kalau mau
   nyalain debug window pas app utama jalan, bug yang sama bakal muncul.
2. **Rambut sedikit "naik"/floating dari posisi seharusnya + geter-geter
   dikit.** Kemungkinan di `spring_bone.py` — cek dulu: arah `gravity_dir`
   (VRM0 nyimpen ini sebagai dict `{x,y,z}`, sudah di-parse benar, tapi cek
   lagi tanda/arahnya cocok sama world-space Y-up beneran), atau interaksi
   `initialize()`/reset vs auto-recenter tracking yang bikin `tracking_reference`
   ke-capture di momen yang gak pas (liat gimana rambut nempel parent Head
   yang JUGA punya recenter logic sendiri — dua sistem recenter beririsan,
   ini kandidat kuat penyebab bug). Mulai debug dari `verify_spring_bone.py`,
   tambah assertion baru yang spesifik reproduce gejala ini.
3. **Profiling `SpringBoneSystem.update()`** — 65 node fisika, tiap node
   beberapa operasi PyGLM (bukan numpy-vectorized), jalan Python murni tiap
   frame. Belum pernah diukur wall-clock cost-nya. Kalau FPS app utama
   berat, ini tersangka pertama (coba komen baris pemanggilannya di
   `pose.py::compute_joint_matrices` buat A/B compare).
4. **Smoothing tracking kepala/badan belum sehalus VSeeFace.** Pendekatan
   sekarang (slerp per-bone + slew-rate limiter + dead-zone) itu aproksimasi
   yang lumayan, tapi VSeeFace pakai filter kelas produksi (mis. One-Euro-
   Filter) + sumber tracking yang lebih stabil. Upgrade konkret yang
   realistis: implementasi One-Euro-Filter di `pose.py`/`quat_utils.py`
   buat gantiin/melengkapi smoothing yang ada. **Ekspektasi**: bisa
   didekati signifikan, tapi "identik VSeeFace" mungkin butuh juga upgrade
   sumber tracking (bukan cuma filter).
5. **Kualitas rendering** (`renderer.py`): belum ada post-processing
   pipeline (render ke HDR offscreen target → tonemap/gamma), belum ada
   anisotropic texture filtering (texture kelihatan kurang tajam terutama
   sudut miring), `shadow_color`/`receive_shadow_rate` di shader itu CUMA
   tint statis, bukan shadow map beneran. Ini proyek grafis tersendiri,
   effort-nya nontrivial (bukan bug kecil).

## Yang SUDAH beres (jangan dikerjain ulang, tinggal dituning kalau perlu)

- Idle pose gak lagi "ngaco" — bug lama: bone Hips/Spine/Neck selalu ketimpa
  identity-quat lewat rotasi koreksi MediaPipe walau gak ada orang di depan
  kamera. Fixed via flag `is_face_tracking`/`is_pose_tracking` +
  fallback ke `base_offsets`.
- Recenter/reset (`SPACE`) — snap instan ke idle + auto-recenter tiap kali
  tracking baru mulai terdeteksi lagi.
- Safety limit rotasi (`MAX_ROTATION_LIMITS`) — dihitung relatif ke titik
  netral (recenter), bukan orientasi absolut sensor.
- Body tracking (Hips/Spine/Neck): "gerak sedikit" via `TRACKING_SENSITIVITY`
  (default 0.4-0.5), dead-zone anti-jitter (`TRACKING_DEADZONE_DEG`),
  smoothing lebih berat (`BONE_SMOOTHING_SPEED`) dibanding kepala.
  Diverifikasi numerik (lihat riwayat percakapan/commit terkait).
  **Catatan**: kalau perbaikan #2 di atas (recenter fisika vs recenter
  tracking bertabrakan) ternyata systemic, cek juga apa body tracking kena
  efek serupa.
- Spring-bone physics (rambut/rok/bust/hood) — diverifikasi BENAR secara
  numerik (`verify_spring_bone.py`): panjang bone konstan, no penetrasi
  collider, reset menzerokan velocity, toggle disable = rigid seperti
  sebelum fitur ada. (Tapi lihat #2 dan #3 di atas — "benar secara numerik"
  gak berarti "kelihatan pas secara visual" atau "murah secara performa".)
- Fetch ke model face recognition — `FaceRecognitionEngine` jalan di
  background thread, di-fetch in-process tiap frame lewat
  `get_latest_data()`, BUKAN via network/OSC (itu opsional, default off).
- Kamera cross-platform — `_CAMERA_BACKEND` di `modelmonitorv2.py` udah
  platform-aware (Windows: `CAP_DSHOW`, lainnya: `CAP_ANY`).

## Preferensi kerja yang perlu diikuti sesi Claude berikutnya

Pemilik project ini SENGAJA milih "lanjut + belajar sambil debug" ketimbang
rewrite total dari nol — dia ngerasa udah "asal lempar ke AI" terlalu lama
sampai bingung sama kode sendiri, dan mau ngerti apa yang terjadi, bukan
cuma nerima patch. Implikasi buat sesi berikutnya:

- **Jangan langsung main fix semua sekaligus.** Ambil SATU item dari daftar
  "PERLU dikerjain" di atas per sesi, jelasin akar masalahnya dengan
  konkret (bukan cuma "sudah saya perbaiki"), baru eksekusi.
- Kalau nemu perilaku aneh yang belum ke-diagnosis, **jelasin dulu
  hipotesis root cause-nya sebelum ubah kode** (gaya yang sama dipakai
  buat nemuin bug idle position & recenter-vs-fisika di atas) — pemilik
  project mau paham "kenapa", bukan cuma "apa yang diubah".
- Prioritas urutan di atas itu hasil kesepakatan eksplisit, ikuti urutannya
  kecuali pemilik project bilang lain.
