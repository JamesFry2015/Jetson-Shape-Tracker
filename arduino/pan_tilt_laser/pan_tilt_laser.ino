/*
  pan_tilt_laser.ino - Firmware Arduino Uno untuk UAS stereo pan-tilt.

  Hardware:
    - Laser (sinyal)      : D9  (HIGH = ON, aktif-high)
    - Servo pan  SG90     : D5  (sumbu horizontal, sinyal oranye)
    - Servo tilt SG90     : D3  (sumbu vertikal, sinyal oranye)
    - LED bawaan          : D13 (indikator laser ON)
    - USB serial 115200   : ke Jetson Nano (/dev/ttyUSB0)

  Catu daya:
    - SG90 sebaiknya diberi 5V terpisah (>= 2A) dan GND disatukan dengan Uno.
      Kalau kedua servo langsung dari 5V USB Uno, board bisa reset/brownout
      saat servo bergerak bersamaan.
    - Modul laser 3-pin (SIG / 5V / GND): SIG ke D9.
      Laser diode telanjang WAJIB lewat transistor/MOSFET + resistor; jangan
      dibebani langsung dari pin GPIO.
    - Catatan: library Servo memakai Timer1, sehingga analogWrite di pin 9/10
      tidak tersedia. digitalWrite di pin 9 (laser ON/OFF) tetap berfungsi.

  Protokol (satu perintah per baris, diakhiri '\n'):
    P <pan> <tilt> <laser>   atur kedua servo + laser 0/1 (dipakai Jetson)
    S <pan> <tilt>           atur servo saja, laser tetap
    L <0|1>                  atur laser saja
    C                        center 90/90, laser OFF
    T                        self-test: sapuan servo + kedip laser
    ?                        minta status
    PING                     balas PONG

  Failsafe:
    Jika tidak ada perintah valid selama FAILSAFE_TIMEOUT_MS, laser OFF.
    Posisi servo ditahan (tidak mendapat sudut baru) sampai perintah berikutnya.

  Saat boot:
    Servo di 90/90, laser OFF, serial mengirim "READY pan_tilt_laser v1".
*/
#include <Servo.h>

const uint8_t PIN_LASER = 9;
const uint8_t PIN_PAN = 5;   // horizontal
const uint8_t PIN_TILT = 3;  // vertikal
const bool LASER_ACTIVE_HIGH = true;

const float PAN_CENTER = 90.0;
const float TILT_CENTER = 90.0;
const float ANGLE_MIN = 0.0;
const float ANGLE_MAX = 180.0;
const unsigned long FAILSAFE_TIMEOUT_MS = 3000UL;
const size_t MAX_LINE = 64;

Servo panServo;
Servo tiltServo;

float panAngle = PAN_CENTER;
float tiltAngle = TILT_CENTER;
bool laserOn = false;
bool failsafeActive = false;
unsigned long lastCmdMs = 0;

char lineBuf[MAX_LINE];
size_t lineLen = 0;

float clampAngle(float a) {
  if (a < ANGLE_MIN) return ANGLE_MIN;
  if (a > ANGLE_MAX) return ANGLE_MAX;
  return a;
}

void setLaser(bool on) {
  laserOn = on;
  bool level = LASER_ACTIVE_HIGH ? on : !on;
  digitalWrite(PIN_LASER, level ? HIGH : LOW);
  digitalWrite(LED_BUILTIN, on ? HIGH : LOW);
}

void applyServos(float pan, float tilt) {
  panAngle = clampAngle(pan);
  tiltAngle = clampAngle(tilt);
  panServo.write((int)(panAngle + 0.5));
  tiltServo.write((int)(tiltAngle + 0.5));
}

void printStatus() {
  Serial.print(F("STATUS pan="));
  Serial.print(panAngle, 1);
  Serial.print(F(" tilt="));
  Serial.print(tiltAngle, 1);
  Serial.print(F(" laser="));
  Serial.print(laserOn ? 1 : 0);
  Serial.print(F(" failsafe="));
  Serial.println(failsafeActive ? 1 : 0);
}

void selfTest() {
  // Sapuan servo + kedip laser. Hanya berjalan jika diperintah lewat 'T'.
  setLaser(false);
  // Gerak pelan: 1 derajat per 80 ms (~12.5 derajat/detik) agar mekanisme
  // tidak tersentak dan servo/bracket tidak lepas.
  for (int a = 70; a <= 110; a += 1) {
    applyServos(a, TILT_CENTER);
    delay(80);
  }
  for (int a = 110; a >= 70; a -= 1) {
    applyServos(PAN_CENTER, a);
    delay(80);
  }
  applyServos(PAN_CENTER, TILT_CENTER);
  setLaser(true);
  delay(120);
  setLaser(false);
  delay(120);
  setLaser(true);
  delay(120);
  setLaser(false);
  Serial.println(F("TEST selesai"));
}

void handleLine(char *line) {
  // Parser manual dengan strtok + atof/atoi. Jangan pakai sscanf("%f")
  // karena di AVR scanf float tidak aktif secara default (perintah P/S
  // akan diam-diam gagal).
  char *cmdTok = strtok(line, " \t");
  if (cmdTok == NULL) return;

  if (strcmp(cmdTok, "PING") == 0) {
    Serial.println(F("PONG"));
    lastCmdMs = millis();
    failsafeActive = false;
    return;
  }

  char cmd = toupper((unsigned char)cmdTok[0]);

  if (cmd == 'P') {
    char *a = strtok(NULL, " \t");
    char *b = strtok(NULL, " \t");
    char *c = strtok(NULL, " \t");
    if (a && b && c) {
      applyServos(atof(a), atof(b));
      setLaser(atoi(c) != 0);
      lastCmdMs = millis();
      failsafeActive = false;
    }
  } else if (cmd == 'S') {
    char *a = strtok(NULL, " \t");
    char *b = strtok(NULL, " \t");
    if (a && b) {
      applyServos(atof(a), atof(b));
      lastCmdMs = millis();
      failsafeActive = false;
    }
  } else if (cmd == 'L') {
    char *a = strtok(NULL, " \t");
    if (a) {
      setLaser(atoi(a) != 0);
      lastCmdMs = millis();
      failsafeActive = false;
    }
  } else if (cmd == 'C') {
    applyServos(PAN_CENTER, TILT_CENTER);
    setLaser(false);
    lastCmdMs = millis();
    failsafeActive = false;
    Serial.println(F("CENTER"));
  } else if (cmd == 'T') {
    lastCmdMs = millis();
    failsafeActive = false;
    selfTest();
  } else if (cmd == '?') {
    printStatus();
  }
}

void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      lineBuf[lineLen] = '\0';
      handleLine(lineBuf);
      lineLen = 0;
    } else if (lineLen < MAX_LINE - 1) {
      lineBuf[lineLen++] = c;
    } else {
      // Baris terlalu panjang: buang.
      lineLen = 0;
    }
  }
}

void checkFailsafe() {
  if (!failsafeActive && (millis() - lastCmdMs > FAILSAFE_TIMEOUT_MS)) {
    failsafeActive = true;
    if (laserOn) {
      setLaser(false);
    }
    Serial.println(F("FAILSAFE laser=OFF"));
  }
}

void setup() {
  pinMode(PIN_LASER, OUTPUT);
  digitalWrite(PIN_LASER,
               LASER_ACTIVE_HIGH ? LOW : HIGH);  // laser OFF saat boot
  digitalWrite(LED_BUILTIN, LOW);

  panServo.attach(PIN_PAN, 500, 2500);
  tiltServo.attach(PIN_TILT, 500, 2500);
  applyServos(PAN_CENTER, TILT_CENTER);

  Serial.begin(115200);
  lastCmdMs = millis();
  Serial.println(F("READY pan_tilt_laser v1"));
}

void loop() {
  readSerial();
  checkFailsafe();
}
