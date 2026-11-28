# inf_engine_clean

Salinan bersih dari `../inf_engine` — disiapkan buat migrasi ke Fedora.
Logic-nya SAMA PERSIS (gak ada rewrite), yang dibersihin cuma file mati/duplikat.

## Yang SENGAJA gak ikut disalin dari `inf_engine`

- `modelmonitorv3.py` — duplikat 1:1 dari versi LAMA `modelmonitorv2.py`
  (skrip standalone OSC/VMC), gak dipakai `main.py` sama sekali. Kalau
  ternyata masih butuh isinya, ambil manual dari `../inf_engine/modelmonitorv3.py`.
- `__pycache__/`, `.claude/` — build artifact & tooling config, bukan app code.

## Setup di Fedora

Gunakan **Python 3.11**, bukan Python 3.14 bawaan Fedora 43. MediaPipe
0.10.14 belum menyediakan wheel untuk Python 3.14. Kalau Python 3.11 sudah
terpasang:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Alternatif dengan [uv](https://docs.astral.sh/uv/), tanpa mengganti Python
sistem:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Environment `.venv` yang disiapkan dalam sesi setup sudah memakai Python
3.11 lokal di `.python/`. Kedua folder ini harus tetap ada; jangan salin
virtual environment ke mesin lain, buat ulang di sana.

Model MediaPipe (`face_landmarker.task` dan `pose_landmarker_lite.task`)
sudah disertakan. Default karakter **VRM 0.x** adalah
`Model/Alice-2.0-52Blendshape.vrm`. Jalankan dari folder proyek:

```bash
./run.sh
```

Untuk memakai karakter dari lokasi lain:

```bash
VRM_PATH='/lokasi/karakter.vrm' ./run.sh
```

`VRM_PATH` juga boleh relatif ke folder proyek. Kalau variabel tidak diisi,
default-nya `Model/Alice-2.0-52Blendshape.vrm`.

`run.sh` memakai Python dari `.venv` dan menyiapkan alias library OpenGL
lokal untuk Fedora yang hanya memasang `libGL.so.1`/`libEGL.so.1`.
Alias disimpan di `.venv/lib/inf-engine-native`, tanpa mengubah sistem.

Untuk menyelidiki stutter, jalankan `./run.sh --log`. Tekan `M` sesaat
setelah melihat gerakan tersendat, lalu tutup viewer saat selesai.
Setiap sesi menulis satu `logs/stutter-*.csv` berisi metrik numerik.
Kolom `prev_frame_ms` mengukur interval sejak awal frame sebelumnya.
Durasi tahap di baris yang sama mengukur pekerjaan frame saat ini di CPU,
termasuk waktu mengirim draw ke OpenGL. Timestamp sampel yang berulang
berarti beberapa frame memakai hasil deteksi yang sama.

Viewer membutuhkan desktop dan OpenGL 3.3. Tracking membutuhkan webcam
yang dapat dibuka OpenCV; cek `ls /dev/video*` dan sesuaikan `CAMERA_INDEX`
di `config.py` bila perlu. Tanpa webcam, viewer tetap dapat menampilkan
pose idle, tetapi tracking tidak aktif.

Verifikasi fisika tanpa membuka window/kamera (tetap butuh file VRM):

```bash
VRM_PATH='/lokasi/karakter.vrm' .venv/bin/python verify_spring_bone.py
```

Jangan pasang `opencv-python`/`opencv-python-headless` di environment yang
sama. `opencv-contrib-python` sudah menyediakan `cv2` dan memenuhi
dependency MediaPipe. Pin NumPy 1.26 dipakai untuk kompatibilitas biner
MediaPipe lama.

## Kontrol

- `WASD` + `Q`/`E` — geser karakter (X/Z/Y)
- Panah — rotasi kamera, scroll — zoom
- `P` — toggle mode pan kamera
- `SPACE` — recenter (reset pose kepala/badan ke idle + physics rambut ikut direset)
- `T` — toggle mode kalibrasi bone live (lihat `pose_tuner.py` buat daftar kontrol lengkapnya)

## Hal yang PERLU diperhatikan sebelum/pas migrasi ke Fedora (belum difix, sengaja ditunda)

1. ~~`cv2.CAP_DSHOW` di `modelmonitorv2.py` itu backend Windows-only~~ —
   **SUDAH DIBERESKAN**: sekarang platform-aware lewat `_CAMERA_BACKEND`
   (`sys.platform`) — Windows tetap `CAP_DSHOW`, platform lain jatuh ke
   `cv2.CAP_ANY` (OpenCV auto-pilih backend yang ke-compile, biasanya V4L2
   di Linux).
2. **Mode debug standalone (`python modelmonitorv2.py` langsung, atau
   `config.DEBUG_SHOW_CAMERA_WINDOW=True`) motong `cv2.imshow()`/`waitKey()`
   dari background thread** — ini pola yang gak thread-safe di OpenCV HighGUI,
   penyebab kenapa `python modelmonitorv2.py` kerasa lebih lag dibanding
   `python modelmonitorv3.py` (yang single-threaded, imshow di main thread).
   Gak mempengaruhi `main.py` (app utama) selama debug window default off.
3. **Smoothing tracking kepala/badan** belum sehalus VSeeFace — pendekatan
   sekarang (slerp + slew-rate limiter di `pose.py`) itu aproksimasi, bukan
   filter kelas produksi (semacam One-Euro-Filter). Belum ditambah.
4. **Rendering** (`renderer.py`) belum ada post-processing pipeline
   (tonemap/gamma/HDR) atau shadow mapping beneran — `shadow_color` itu cuma
   tint statis. Texture terasa kurang HD sebagian juga karena belum ada
   anisotropic filtering.
5. **Spring-bone physics** (`spring_bone.py`, 65 node rambut/rok/bust/hood)
   sudah diverifikasi BENAR secara numerik (`verify_spring_bone.py`), tapi
   BELUM di-profiling secara wall-clock — kalau FPS app utama kerasa berat,
   ini salah satu tersangka pertama yang perlu diukur (coba komen sementara
   `self.spring_bones.update(dt, cache)` di `pose.py` buat bandingin).
