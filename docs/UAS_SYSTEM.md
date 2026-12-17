# Sistem UAS: Stereo Vision Pan-Tilt Target Pointer

Dokumen ini menjelaskan sistem lengkap yang sedang dibangun untuk UAS AI for
Robotics. Panduan kalibrasi stereo dan pengukuran dasar tetap ada di
`README.md`.

## 1. Tujuan

Membangun sistem yang secara otomatis:

1. Mendeteksi minimal 3 target berbeda (warna + bentuk).
2. Menghitung disparity dan koordinat 3D `(X, Y, Z)` target relatif kamera.
3. Mengarahkan mekanisme pan-tilt 2-axis agar pointer (laser Class 2) menunjuk
   target.
4. Menampilkan citra, target, koordinat 3D, jarak, sudut pan/tilt, dan status.
5. Masuk kondisi aman (servo berhenti, pointer mati) jika target hilang atau
   depth tidak valid.

## 2. Arsitektur

![Diagram arsitektur](images/architecture.png)

Diagram sumber: `docs/diagrams/architecture.dot`. Ringkasan aliran data:

```
┌──────────────────┐
│ 2x IMX219 stereo │  1280x720 @ 30 fps, sensor-id 0=kiri, 1=kanan
└────────┬─────────┘
         │ frame BGR (GStreamer fdsink)
         ▼
┌──────────────────┐
│ TargetDetector   │  HSV + contour half-res (cepat): lingkaran merah,
│                  │  kotak hijau, segitiga biru
└────────┬─────────┘
         │ bbox + kontur (koordinat resolusi penuh)
         ▼
┌──────────────────┐
│ DepthEngine      │  rektifikasi penuh + SGBM ROI di sekitar target,
│                  │  Z = fx * B / d (full-frame untuk evaluasi depth)
└────────┬─────────┘
         │ rectified_left + disparity + 3D
         ▼
└────────┬─────────┘
         │ bbox, centroid, mask
         ▼
┌──────────────────┐
│ DepthEngine      │  depth per target (interior / cincin sekitar target)
│                  │  X, Y dari centroid terrektifikasi
└────────┬─────────┘
         │ X, Y, Z
         ▼
┌──────────────────┐
│ Geometry         │  offset kamera-pointer -> pan/tilt
│ AimController    │  limit sudut + slew rate
└────────┬─────────┘
         │ sudut servo
         ▼
┌──────────────────┐        ┌─────────────────┐
│ Arduino Uno      │        │ Laser Class 2   │
│ D5 pan, D3 tilt  │        │ D9 + driver     │
│ D9 laser, D13 LED│        │ LED D13         │
└──────────────────┘        └─────────────────┘
         ▲
         │ closed-loop titik laser (opsional)
┌────────┴─────────┐
│ GUI + CSV logger │  state, X/Y/Z, jarak, sudut, error pointing
└──────────────────┘
```

## 3. Status komponen

| Komponen | Status |
|---|---|
| Akses 2 kamera IMX219 1280x720 | selesai |
| Kalibrasi stereo + rektifikasi | selesai (27 view, RMS 1.20 px) |
| Depth engine + validasi wraparound | selesai |
| Deteksi 3 target warna+bentuk | selesai |
| 3D localization per target | selesai |
| Geometri pan/tilt + offset pointer | selesai (perlu kalibrasi fisik) |
| Backend servo mock / PCA9685 / GPIO / Arduino | selesai (mock + Arduino teruji) |
| Firmware Arduino Uno pan-tilt + laser | selesai, ter-flash, handshake & failsafe teruji |
| Integrasi kamera asli + Arduino (state SAFE) | selesai (servo hold 90/90, laser OFF) |
| GUI + state machine + CSV logger | selesai |
| Evaluasi depth, pointing, mono vs stereo | selesai |
| Kartu target A4 siap cetak | selesai (`targets/*.pdf`) |
| Mekanisme pan-tilt fisik + laser | **belum dirakit** |
| Pengujian 30/60/100 cm | **belum** |
| Dokumentasi hasil + video + GitHub | **belum** |

## 4. Hardware

Konfigurasi aktual kelompok ini memakai **Arduino Uno** sebagai pengendali
servo dan laser melalui USB serial dari Jetson:

- NVIDIA Jetson Nano Developer Kit (JetPack 4.x, Ubuntu 18.04).
- 2x kamera CSI IMX219 (sudah terpasang, modul rotasi 180 derajat).
- Arduino Uno (CH340 clone di `/dev/ttyUSB0`) + kabel USB.
- 2x servo SG90: **pan/horizontal = D5**, **tilt/vertikal = D3**.
- Laser pointer merah Class 2: **sinyal = D9**, LED D13 sebagai indikator.
- Adaptor 5 V terpisah (≥ 2 A) untuk servo/laser, GND disatukan dengan Uno.

![Diagram wiring Arduino Uno](images/wiring_arduino.png)

Diagram sumber: `docs/diagrams/wiring_arduino.dot`. Wiring ringkas:

```
Jetson USB  -> Arduino Uno USB (serial 115200, juga 5V logika)
Uno D3      -> sinyal servo tilt/vertikal (oranye)
Uno D5      -> sinyal servo pan/horizontal (oranye)
Uno D9      -> SIG modul laser  (aktif-high; LED D13 menyala saat ON)
Uno GND     -> GND adaptor + GND modul laser + GND servo (common ground)
Adaptor +5V -> VCC servo pan, VCC servo tilt, VCC modul laser
              (jangan hubungkan +5V adaptor ke pin 5V Uno)
```

Catatan penting:

- **Jangan** memberi daya kedua servo dari pin 5 V Uno/Jetson saat keduanya
  bergerak bersamaan; lonjakan arus bisa membuat Uno reset (brownout).
- Modul laser 3-pin (SIG/5V/GND) boleh langsung ke D9 selama modul sudah punya
  driver sendiri. Laser diode telanjang **wajib** lewat transistor/MOSFET +
  resistor, jangan dibebani langsung dari pin GPIO.
- Library `Servo` memakai Timer1 sehingga PWM `analogWrite` di D9 tidak
  tersedia; `digitalWrite` D9 untuk ON/OFF tetap berfungsi.
- Firmware mematikan laser otomatis (failsafe) jika 3 detik tidak ada perintah
  valid. Servo menahan sudut terakhir.
- Laser Class 2 tetap berbahaya jika diarahkan ke mata atau permukaan
  reflektif. Arahkan ke target matte dan matikan saat tidak dipakai.

Alternatif backend (masih tersedia di kode): PCA9685 I2C (channel 0 pan,
channel 1 tilt) atau PWM GPIO Jetson (pin 32/33 BOARD), laser via MOSFET pada
pin 12. Backend dipilih lewat `--servo {mock,arduino,pca9685,gpio}` dan
`--pointer {mock,arduino,gpio}`.

### Izin port serial

`/dev/ttyUSB0` (CH340) default dimiliki `root:dialout` mode `660`. Agar user
`kelompok7` bisa membuka port tanpa langkah manual setiap boot:

```bash
sudo usermod -aG dialout $USER   # logout/login sekali, atau reboot
```

Alternatif permanen: salin `arduino/99-pan-tilt-laser.rules` ke
`/etc/udev/rules.d/`, lalu jalankan
`sudo udevadm control --reload-rules && sudo udevadm trigger`. Selama
`/dev/ttyUSB0` belum bisa dibuka, jalankan
`sudo chmod a+rw /dev/ttyUSB0` sekali (sementara sampai replug/reboot).

Jangan buka Serial Monitor Arduino IDE bersamaan dengan aplikasi Python;
keduanya berebut port yang sama.

## 5. Konfigurasi

Semua parameter ada di `config.py`:

- `CALIB_PATH`: file `stereo_calibration.npz`.
- `DEPTH_SCALE`, `DEPTH_NUM_DISPARITIES`: default 0.5 dan 160 (setara 320
  pada resolusi penuh, cukup untuk 30 cm).
- `DETECT_SCALE`: default 0.5; detektor warna/bentuk bekerja pada setengah
  resolusi lalu mengembalikan kontur/bbox ke koordinat 1280x720, sehingga
  deteksi turun dari ~0.49 s menjadi ~0.04 s per frame.
- Tracking live memakai `DepthEngine.locate_roi()`: SGBM hanya dihitung pada
  crop ROI di sekitar target (termasuk margin cincin) sehingga ~0.03-0.05 s
  per frame, bukan ~0.8 s full-frame. `compute()` full-frame tetap dipakai
  `measure_depth.py`/`evaluate_depth.py` untuk pengukuran depth.
- `TARGETS`: HSV, bentuk, dan ukuran fisik target (untuk mode monocular).
- `SERVO_BACKEND`: `mock`, `arduino`, `pca9685`, atau `gpio` (default
  `mock`; beri `--servo arduino` saat menjalankan aplikasi).
- `PAN_*`, `TILT_*`: center, batas, arah, kecepatan maksimum
  (`SERVO_MAX_SPEED_DEG_S = 15.0` derajat/detik agar mekanisme tidak
  tersentak; self-test firmware juga 1 derajat per 80 ms).
- `ARDUINO_PORT`, `ARDUINO_BAUD`, `ARDUINO_READY_TIMEOUT_S`: koneksi Uno
  (default `/dev/ttyUSB0`, 115200, 4 detik).
- `POINTER_OFFSET_M`: offset pointer terhadap kamera kiri (X kanan, Y bawah,
  Z depan), diukur setelah rig dirakit.
- `CAMERA_ON_PLATFORM`: **default `False`** (kamera diam, sudut servo
  dihitung absolut dari sudut kamera sehingga tidak windup ke batas 20/160
  selama mekanisme belum dirakit). Setelah kamera ikut berputar bersama
  pan-tilt, jalankan dengan `--camera-on-platform` (atau ubah `True` di
  `config.py`) untuk mode incremental closed-loop. Flag `--camera-fixed`
  memaksa mode kamera diam.
- Laser hanya ON pada state `POINT` (error residual ≤ `AIM_TOLERANCE_DEG`);
  selama `AIM`, `SAFE`, dan `SEARCH` laser OFF. Di `SEARCH`, setelah
  `SAFE_RETURN_TO_CENTER_S` (5 s) servo kembali pelan ke tengah (90/90).
- `POINTER_BACKEND`, `POINTER_GPIO_PIN`, `POINTER_ACTIVE_HIGH`: kontrol laser
  (`--pointer arduino` memakai Uno D9).

## 6. Matematika

Kedalaman dari disparity:

```
Z = fx * B / d
```

dengan `fx` dari `P1`, `B` baseline (meter), dan `d` disparity (piksel).
Koordinat lateral:

```
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
```

Sudut pointer dengan offset `(ox, oy, oz)`:

```
vx = X - ox
vy = Y - oy
vz = Z - oz
pan  = atan2(vx, vz)
tilt = atan2(-vy, sqrt(vx^2 + vz^2))
```

`pan` positif ke kanan, `tilt` positif ke atas. `AimController` memetakan
sudut platform ke sudut servo, membatasi limit, dan membatasi kecepatan
perubahan. Jika kamera ikut berputar, sudut target ditambahkan ke sudut
platform saat ini; jika kamera diam, sudut target menjadi perintah absolut.

## 7. Menjalankan tanpa hardware

Replay data rekaman:

```bash
cd ~/stereo_lab
python3 tracking_app.py --replay /path/ke/folder \
    --servo mock --pointer mock
```

Folder replay harus berisi `left*.png` dan `right*.png` berpasangan.

Kamera langsung dengan servo mock:

```bash
python3 tracking_app.py --servo mock --pointer mock
```

Kondisi aman diuji dengan tidak menampilkan target: servo hold saat `SAFE`,
laser OFF; setelah 5 s dalam `SEARCH` servo kembali pelan ke tengah 90/90.

Demo lengkap tanpa hardware (gambar sintetis, bukan pengganti kalibrasi asli):

```bash
python3 tools/make_synthetic_demo.py --output /tmp/stereo_demo
python3 tracking_app.py --calib /tmp/stereo_demo/calib.npz \
    --replay /tmp/stereo_demo --loop --servo mock --pointer mock
```

![Demo antarmuka sintetis](images/synthetic_demo.png)

## 8. Menjalankan dengan hardware

Setelah rig dirakit dan `config.py` disesuaikan, dengan Arduino Uno:

```bash
cd ~/stereo_lab
# Pastikan tidak ada Serial Monitor Arduino IDE yang terbuka.
python3 tracking_app.py --servo arduino --pointer arduino
```

Uji cepat tanpa GUI (mis. saat target belum dipasang; harus berakhir `SAFE`,
servo 90/90, laser OFF):

```bash
python3 tracking_app.py --servo arduino --pointer arduino \
    --no-gui --duration 8
```

Uji manual firmware (opsional, dari Python):

```bash
python3 -c "from arduino_link import ArduinoLink; l=ArduinoLink(); l.open(); print(l.status()); l.center(); l.close()"
```

Firmware Arduino IDE: buka `arduino/pan_tilt_laser/pan_tilt_laser.ino`,
pilih board **Arduino Uno** dan port `/dev/ttyUSB0`, lalu upload. Dari CLI:

```bash
cd ~/arduino-1.8.19
./arduino --upload --board arduino:avr:uno --port /dev/ttyUSB0 \
    ~/stereo_lab/arduino/pan_tilt_laser/pan_tilt_laser.ino
```

Langkah kalibrasi mekanik:

1. Pasang kamera dan pointer pada platform, catat offset fisik.
2. Isi `POINTER_OFFSET_M` (ukur dengan penggaris).
3. Set `PAN_CENTER_DEG`, `TILT_CENTER_DEG`, `PAN_SIGN`, `TILT_SIGN`.
4. Set limit `PAN_MIN/MAX`, `TILT_MIN/MAX` agar tidak menabrak bracket.
5. Uji manual dengan `--servo arduino --pointer mock`, lalu nyalakan laser
   (`--pointer arduino`; perhatikan LED D13 dan titik laser).
6. Arahkan target di tengah; koreksi offset sampai titik laser mendekati
   pusat target.
7. Aktifkan closed-loop titik laser (`LASER_SPOT_ENABLED=True`).

## 9. Evaluasi

Depth terhadap jarak meteran:

```bash
python3 evaluate_depth.py --manifest tests/depth_manifest.csv
```

Manifest minimal:

```csv
left,right,truth_m,roi_x,roi_y,roi_size
pairs/left_00.png,pairs/right_00.png,0.600,640,360,30
```

`tests/depth_manifest.example.csv` hanya template; ganti path dan `truth_m`
dengan hasil pengukuran meteran yang sebenarnya.

Log tracking (success rate, pointing error, response time, mono vs stereo):

```bash
python3 evaluate_tracking.py logs/track_*.csv --radius-cm 5
```

Tekan `r` di aplikasi setiap awal percobaan agar setiap trial tercatat.
Isi `--truth 0.60` saat menjalankan aplikasi agar error depth ikut dihitung.

## 10. Protokol pengujian UAS

### Kartu target siap cetak

`targets/` berisi PDF A4 (plus preview PNG) dengan ukuran eksak sesuai
`config.py`:

| File | Target | Ukuran fisik | Warna (RGB) | HSV OpenCV |
|---|---|---|---|---|
| `target_red_circle.pdf` | lingkaran merah | diameter 10 cm | `#d00000` | H 0, S 255, V 208 |
| `target_green_square.pdf` | kotak hijau | sisi 10 cm | `#009a44` | H 73, S 255, V 154 |
| `target_blue_triangle.pdf` | segitiga biru | sisi 12 cm | `#0047ab` | H 108, S 255, V 171 |

Ketiga warna berada di dalam rentang HSV `TARGETS` di `config.py`. Cetak
dengan skala **100% / Actual size**, lalu verifikasi garis skala 10 cm memakai
penggaris. Tempel di karton/dinding datar yang bertekstur di sekitarnya
(cincin tekstur dipakai sebagai fallback depth). Buat ulang dengan:

```bash
python3 tools/make_target_cards.py --output targets
```

### Matriks percobaan

- 3 target: merah lingkaran, hijau kotak, biru segitiga.
- 3 jarak: 30 cm, 60 cm, 100 cm (diukur dari pusat kamera kiri ke permukaan
  target dengan meteran).
- 3 posisi horizontal: kiri, tengah, kanan (geser target ±15 cm dari sumbu
  kamera, atau sesuai lebar bidang pandang pada jarak tersebut).
- 2 ketinggian: rendah dan tinggi (pusat target ±8 cm dari tinggi pusat
  kamera, sekitar tinggi meja dan sedikit di atasnya).
- 5 percobaan pointing per kombinasi.

Dengan demikian ada 3 × 3 × 3 × 2 = 54 kombinasi dan 270 percobaan. Daftar
lengkap ada di `tests/tracking_plan.csv` (kolom `status` untuk mencatat
selesai/belum). Urutan praktis: mulai dari jarak 60 cm untuk menyetel offset
dan limit, lalu 30 cm dan 100 cm. Untuk setiap percobaan:

1. Letakkan target pada posisi kombinasi, ukur jarak aktual dengan meteran.
2. Jalankan `python3 tracking_app.py --servo arduino --pointer arduino
   --truth <jarak_m>` (tambahkan `--mono` untuk sesi pembanding monocular).
3. Tekan `r` untuk memulai trial baru, tunggu state `POINT` menetap, catat
   waktu respons; ukur pointing error (jarak titik laser ke pusat target) atau
   biarkan kolom `pointing_error_cm` diisi dari deteksi titik laser.
4. Tekan `r` lagi untuk percobaan berikutnya setelah target digeser.
5. Uji perpindahan target (pindah mendadak ke target lain) dan kehilangan
   target (tutup target): pastikan state kembali `SEARCH`/`SAFE`, laser OFF,
   servo menahan posisi, dan tidak ada gerakan liar.

Yang dicatat:

- Jarak aktual (meteran) vs `Z` stereo dan `Z` monocular.
- Error absolut dan rata-rata error depth.
- Pointing error (cm) antara titik laser dan pusat target.
- Success rate: persentase titik laser di dalam area target.
- Waktu respons: dari target terdeteksi sampai state `POINT`.
- Uji perpindahan target dan target hilang (state `SAFE`, servo hold,
  laser OFF; `SEARCH` > 5 s lalu kembali pelan ke tengah).
- Perbandingan monocular vs stereo memakai target dan kalibrasi yang sama.

## 11. Batasan yang diketahui

- SGBM full-frame pada setengah resolusi (640x360, 160 disparity) masih
  membutuhkan ~0.7-0.8 detik per frame di Jetson Nano (OpenCV 3.2 tanpa
  CUDA). Karena itu tracking live hanya menjalankan SGBM pada ROI target
  (`locate_roi`, ~0.03-0.05 s untuk target 60-100 cm); tanpa target tidak
  ada SGBM sehingga feed GUI tetap responsif.
- `numDisparities` harus cukup untuk jarak terdekat. Untuk rig ini,
  30 cm membutuhkan minimal 256 pada full-res; default sistem memakai 160
  pada half-res (setara 320).
- Checkerboard periodik dapat menyebabkan aliasing disparity. Validasi depth
  harus memakai target non-periodik.
- Target berwarna solid di permukaan polos dapat menghasilkan depth invalid;
  depth engine memakai cincin di sekitar target sebagai fallback.
- Deteksi titik laser merah pada target merah bisa gagal karena warna
  menyatu; closed-loop bersifat opsional dan kondisi aman tetap aktif.

## 12. Checklist repository UAS

- [x] Source code dan `requirements.txt`.
- [x] Diagram arsitektur dan wiring (gambar di `docs/images/`).
- [x] Firmware Arduino Uno + backend serial + uji integrasi SAFE.
- [x] Kartu target siap cetak + matriks percobaan (`tests/tracking_plan.csv`).
- [ ] `README.md` final berisi ringkasan, hardware, wiring, instalasi.
- [ ] Hasil kalibrasi dan parameter transformasi pointer.
- [ ] Tabel hasil pengujian depth dan pointing.
- [ ] Foto/screenshot dan video demonstrasi.
- [ ] Tabel pembagian tugas anggota.
- [ ] Repository GitHub publik.
