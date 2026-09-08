# inf_engine_clean

Salinan bersih dari `../inf_engine` — disiapkan buat migrasi ke Fedora.
Logic-nya SAMA PERSIS (gak ada rewrite), yang dibersihin cuma file mati/duplikat.

## Yang SENGAJA gak ikut disalin dari `inf_engine`

- `modelmonitorv3.py` — duplikat 1:1 dari versi LAMA `modelmonitorv2.py`
  (skrip standalone OSC/VMC), gak dipakai `main.py` sama sekali. Kalau
  ternyata masih butuh isinya, ambil manual dari `../inf_engine/modelmonitorv3.py`.
- `Model/Alice-2.0-52Blendshape.vrm` (copy lokal) — `config.py` sudah pakai
  path `../../Model/...` (folder `VuiTuber/Model/` yang shared), jadi copy
  lokal 30MB ini redundant. Kalau struktur folder di Fedora beda, sesuaikan
  `config.VRM_PATH`.
- `__pycache__/`, `.claude/` — build artifact & tooling config, bukan app code.

## Setup di Fedora

```bash
cd inf_engine_clean
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pastikan juga folder `VuiTuber/Model/` (dua level di atas folder ini) ada
dan berisi file VRM yang di-pointing `config.VRM_PATH` — sesuaikan kalau
struktur foldernya beda dari Windows.

Jalankan: `python main.py`

## Kontrol

- `WASD` + `Q`/`E` — geser karakter (X/Z/Y)
- Panah — rotasi kamera, scroll — zoom
- `P` — toggle mode pan kamera
- `SPACE` — recenter (reset pose kepala/badan ke idle + physics rambut ikut direset)
- `T` — toggle mode kalibrasi bone live (lihat `pose_tuner.py` buat daftar kontrol lengkapnya)

## Hal yang PERLU diperhatikan sebelum/pas migrasi ke Fedora (belum difix, sengaja ditunda)

1. **`cv2.CAP_DSHOW` di `modelmonitorv2.py` (`_worker_loop`) itu backend Windows-only
   (DirectShow).** Di Linux ini harus diganti (biasanya cukup buang argumen
   backend-nya, biar OpenCV auto-pilih V4L2, atau eksplisit `cv2.CAP_V4L2`).
   **Ini BUKAN cuma soal rapi-rapi — kalau gak diganti, capture kamera
   kemungkinan besar GAK JALAN SAMA SEKALI di Fedora**, beda dari
   masalah-masalah lain di bawah yang "cuma" soal kualitas/performa.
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
