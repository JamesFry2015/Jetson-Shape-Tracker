# Stereo Camera Calibration & Distance Measurement

Praktikum stereo vision dengan NVIDIA Jetson Nano dan dua kamera CSI IMX219.

> Sistem UAS lengkap (deteksi 3 target, pan-tilt, laser pointer, evaluasi)
> dijelaskan di [`docs/UAS_SYSTEM.md`](docs/UAS_SYSTEM.md). Dokumen ini fokus
> pada kalibrasi stereo dan pengukuran dasar.
>
> Ringkasan hardware UAS: Jetson Nano + 2x IMX219, Arduino Uno sebagai
> pengendali servo pan/horizontal (D5), servo tilt/vertikal (D3), dan laser
> Class 2 (D9) lewat
> USB serial. Diagram arsitektur/wiring ada di `docs/images/`, firmware di
> `arduino/pan_tilt_laser/`, kartu target siap cetak di `targets/`, dan
> matriks percobaan di `tests/tracking_plan.csv`. Menjalankan dengan hardware:
> `python3 tracking_app.py --servo arduino --pointer arduino`.

## Environment yang diuji

- Jetson Nano, L4T/Ubuntu 18.04, `aarch64`
- Python 3.6.9, NumPy 1.13.3, OpenCV 3.2.0
- `nvarguscamerasrc` tersedia; `/dev/video0` dan `/dev/video1` terdeteksi sebagai `imx219`
- Build OpenCV di perangkat ini **tidak memiliki backend GStreamer**. Karena itu
  kamera diakses melalui proses `gst-launch-1.0` dan frame BGR dibaca dari
  `fdsink`. Pipeline tetap GStreamer penuh:
  `nvarguscamerasrc -> NV12 -> nvvidconv (flip 2) -> BGRx -> videoconvert
  -> BGR -> videorate 30 fps -> fdsink`.
- Modul kamera pada rig ini terpasang rotasi 180 derajat. Default skrip memakai
  `nvvidconv flip-method=2` agar gambar tegak. Ini juga membuat objek pada
  kamera kanan bergeser ke kiri (disparitas positif), sesuai asumsi
  `StereoSGBM(minDisparity=0)`. Jika modul diputar fisik menjadi tegak,
  gunakan `--flip-method 0` secara konsisten.

## Struktur

```
stereo_lab/
├── camera_utils.py          # pembuka dua kamera CSI lewat GStreamer
├── test_cameras.py          # uji sensor-id=0 dan sensor-id=1
├── live_stereo.py           # live preview dua kamera + simpan pasangan
├── capture_pairs.py         # ambil 25 pasangan gambar (Enter, tanpa GUI)
├── capture_plan.py          # panduan urutan pose checkerboard
├── calibrate_stereo.py      # kalibrasi individual + stereo
├── measure_depth.py         # rektifikasi, SGBM, point cloud, median ROI
├── pairs/                   # left_XX.png dan right_XX.png
├── camera_test_*.png        # snapshot hasil uji kamera
└── stereo_calibration.npz   # dibuat setelah kalibrasi
```

## Persiapan papan

- Papan checkerboard: **8 x 10 kotak**, menghasilkan **7 x 9 inner corners**.
- Ukuran sisi kotak harus **20 mm (0,020 m)** setelah dicetak. Jangan gunakan
  opsi "fit to page"; cetak 100% lalu ukur dengan penggaris.
- Seluruh papan harus terlihat di kedua kamera pada setiap pengambilan.
- Posisi dan orientasi kedua kamera tidak boleh berubah selama pengambilan
  dataset sampai pengukuran selesai.

### Syarat sebaran dataset (penting)

RMS kecil **bukan** jaminan kalibrasi bagus. Distorsi lensa hanya bisa
diestimasi jika papan pernah muncul di tepi/sudut gambar dan pada jarak
berbeda. Pada dataset kelompok ini papan selalu berada di x 506-804 dan
y 181-567 dari 1280x720, dengan variasi ukuran hanya 2%. Akibatnya model
distorsi overfit (k3 = -13), peta rektifikasi meledak, dan hasil rektifikasi
berbentuk lingkaran.

Aturan praktis:

- Papan harus mencapai **minimal 80% lebar dan tinggi gambar** (termasuk
  tepi/sudut).
- Jarak papan bervariasi kira-kira **0,3-1,5 m**; ukuran papan di gambar
  sebaiknya berubah minimal 20%.
- Sudut miring (yaw/pitch/roll) bervariasi sampai sekitar 30-35 derajat.
- 25-30 pasangan; makin banyak makin baik.

`capture_pairs.py` dan `live_stereo.py` menampilkan saran pose untuk setiap
nomor pengambilan (lihat `capture_plan.py`). Ikuti urutan tersebut agar
sebaran otomatis memenuhi syarat.

## Alur eksekusi

```bash
cd ~/stereo_lab
```

### 1. Uji kedua kamera

```bash
python3 test_cameras.py
```

Secara default skrip memakai `--flip-method 2` (modul terpasang terbalik).
Kedua kamera selalu memakai nilai flip yang sama. Sensor `0` dipetakan ke kiri
dan sensor `1` ke kanan. Jika modul kamera diputar fisik, jalankan dengan
`--flip-method 0`.

### 2. Ambil 25 pasangan gambar

Ada dua pilihan; gunakan salah satu, jangan mencampur keduanya dalam satu sesi
kalibrasi.

#### A. Live preview + tombol simpan

```bash
python3 live_stereo.py
```

Jendela menampilkan kamera kiri dan kanan berdampingan pada resolusi preview
1280 px (dapat diubah dengan `--window-width 1600`). Kontrol:

- `s` — simpan pasangan resolusi penuh berikutnya ke `pairs/`
- `q` atau `Esc` — keluar

Klik jendela live terlebih dahulu agar fokus keyboard diterima. Tekan `s`
sebanyak 25 kali sambil mengubah posisi papan. Nomor file dipilih
otomatis dari indeks berikutnya sehingga dataset lama tidak tertimpa. Preview
dirender oleh CPU sehingga laju jendela biasanya sekitar 20-25 fps; akuisisi
kamera tetap 30 fps.

Untuk demo durasi tertentu tanpa menekan `q`:

```bash
python3 live_stereo.py --duration 10
```

#### B. Terminal tanpa GUI

```bash
python3 capture_pairs.py
```

Gunakan opsi `--flip-method` yang sama dengan uji kamera. Tekan **Enter** untuk
setiap pasangan, lalu ubah posisi/jarak/sudut papan di antara pengambilan.
File yang dihasilkan: `pairs/left_00.png` ... `pairs/left_24.png` dan pasangan
kanannya. Untuk menimpa dataset lama:

```bash
python3 capture_pairs.py --overwrite
```

### 3. Kalibrasi

```bash
python3 calibrate_stereo.py
```

Hasil utama:

- `Left RMS`, `Right RMS`, `Stereo RMS` dalam piksel
- `Estimated Baseline` dalam meter
- laporan **sebaran papan** (jelajah x/y dan variasi jarak)
- `stereo_calibration.npz` berisi `K1, D1, K2, D2, R, T, R1, R2, P1, P2, Q,
  mapLx, mapLy, mapRx, mapRy` beserta metadata kalibrasi.

RMS di bawah 1 piksel biasanya baik, tetapi tetap periksa laporan sebaran dan
pemeriksaan kualitas. Skrip sekarang **menolak menyimpan** hasil jika
rektifikasi tidak valid (focal length P1 negatif, ROI rektifikasi kosong,
atau koefisien distorsi ekstrem). Gunakan `--force` hanya untuk keperluan
inspeksi.

### 4. Ukur jarak

```bash
python3 measure_depth.py \
  --left pairs/left_00.png \
  --right pairs/right_00.png
```

Letakkan objek bertekstur di tengah gambar, tepat pada ROI 30 x 30 piksel.
Output visualisasi:

- `rectified_left.png` (dengan kotak ROI)
- `rectified_right.png`
- `disparity.png` (COLORMAP_JET)

Nilai yang dicetak adalah median jarak 3D pada ROI, setelah filter disparitas
positif dan jarak 0-10 m.

Opsi berguna:

```bash
# Pindahkan ROI ke objek (pusat ROI dalam piksel)
python3 measure_depth.py --roi-x 850 --roi-y 380

# Ubah ukuran ROI
python3 measure_depth.py --roi-size 50

# Objek dekat: perluas rentang disparity
python3 measure_depth.py --num-disparities 320
```

### Batas jarak pengukuran

Dengan baseline `B` dan focal length `f` (dari `P1`), disparity objek pada
jarak `Z` adalah `d = f*B/Z`. Karena `numDisparities` membatasi `d` maksimum,
jarak terdekat yang bisa diukur adalah:

```
Z_min = f * B / (numDisparities - 1)
```

Contoh rig ini (`f = 1248 px`, `B = 0,0603 m`):

| numDisparities | Z minimum |
|---|---|
| 128 | 0,59 m |
| 256 | 0,295 m |
| 320 | 0,236 m |

Objek pada 0,39 m menghasilkan disparity sekitar 192 px. Dengan
`numDisparities=128`, disparity itu tidak muat dan SGBM dapat memberi jarak
**palsu** (wraparound), bukan hanya gagal. Untuk pengujian 30-100 cm gunakan
`--num-disparities 320`. `measure_depth.py` menolak hasil jika lebih dari 2%
piksel menyentuh batas disparity.

## Troubleshooting

- **`No cameras available` / kamera gagal dibuka**: pastikan tidak ada proses
  lain yang memakai kamera, lalu cek ulang dengan
  `gst-launch-1.0 nvarguscamerasrc sensor-id=0 ! fakesink`.
  Bila perlu: `sudo systemctl restart nvargus-daemon`.
- **Frame timeout**: periksa kabel CSI, pencahayaan, dan proses
  `gst-launch-1.0` yang masih berjalan.
- **Pola checkerboard tidak ditemukan**: pastikan seluruh papan terlihat,
  kontras cukup, tidak blur, dan jumlah inner corner benar 7 x 9.
- **`resolusi gambar ... != resolusi kalibrasi`**: gambar uji harus berasal
  dari kamera dan resolusi yang sama dengan dataset kalibrasi. Jangan resize.
- **RMS kecil tetapi hasil rektifikasi aneh / ROI 0 piksel valid**: ini tanda
  kalibrasi overfit, bukan masalah ROI. Cek laporan sebaran papan; jika papan
  hanya di tengah dan jaraknya seragam, ambil ulang dataset. Gejala khas:
  `P1 fx` negatif, ROI rektifikasi sangat kecil, atau |k3| sangat besar.
- **Rectified image berbentuk lingkaran/porthole**: model distorsi ekstrem
  karena sebaran dataset sempit. Harus ambil ulang dataset, bukan diperbaiki
  dengan mengganti ROI.
- **Disparity mentok di batas (`numDisparities - 1`)**: objek lebih dekat dari
  jarak minimum. Naikkan `--num-disparities` ke 256 atau lebih, atau jauhkan
  objek.
- **Tidak ada piksel valid di ROI**: jalankan ulang; skrip sekarang mencetak
  diagnosa (jumlah disparity > 0, disparity maksimum, jarak minimum). Arahkan
  ROI ke objek bertekstur dengan `--roi-x/--roi-y`.
- **Jendela live tidak muncul**: jalankan dari terminal desktop Jetson dan
  pastikan `echo $DISPLAY` tidak kosong. Lewat SSH, gunakan
  `capture_pairs.py` atau aktifkan X11 forwarding.
- **Hasil terbalik / disparitas nol**: default `--flip-method 2` sesuai
  orientasi modul saat ini. Jika kamera diubah posisinya, pakai nilai flip yang
  membuat gambar tegak, lalu ambil ulang dataset dan kalibrasi dari awal.
  Jangan mencampur dataset dengan nilai flip berbeda.

## Catatan implementasi

- `capture_pairs.py`, kalibrasi, dan pengukuran tetap terminal-friendly tanpa
  `cv2.imshow`. Hanya `live_stereo.py` yang membuka jendela GUI.
- Mode live memerlukan desktop grafis (`DISPLAY`). Untuk sesi SSH/headless,
  gunakan `capture_pairs.py`.
- Penulisan gambar/NPZ memakai file sementara lalu `os.replace`, sehingga file
  hasil tidak tertinggal setengah jadi.
- `calibrate_stereo.py` menyelaraskan urutan corner kanan bila
  `findChessboardCorners` memilih titik awal 180 derajat berbeda pada kamera
  kanan; tanpa penyelarasan ini pasangan corner tidak berkorespondensi.
- Dataset sintetis dengan baseline diketahui 60 mm berhasil divalidasi:
  kalibrasi menghasilkan sekitar 60,1 mm dan pengukuran ROI sekitar 0,45 m
  untuk papan pada jarak 0,45 m.
