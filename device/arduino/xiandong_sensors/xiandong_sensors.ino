/*
  仙洞聽濤 感測器端（Arduino Uno）
  讀取：VL53L0X 測距（①⑧ 有人／離開）、MPR121 電容觸控（③ 觸木生春）、EC11 旋轉編碼器（⑥ 曉夜流轉）
  輸出：每 33 ms 一行  D:<距離mm>,T:<觸控位元>,E:<旋鈕計數>   （115200 baud）

  需要安裝的函式庫（Arduino IDE → 工具 → 管理程式庫）：
    - Adafruit_VL53L0X
    - Adafruit MPR121

  接線：
    VL53L0X  VIN→3.3V  GND→GND  SDA→A4  SCL→A5
    MPR121   3.3V→3.3V GND→GND  SDA→A4  SCL→A5   （I2C 位址 0x5A，ADDR 腳接 GND 或空接）
    EC11     A→D2  B→D3  C(中間腳)→GND            （用內建上拉，不用外接電阻）
    MPR121 的 E0~E5 各接一條線到草木模型上的銅箔
*/
#include <Wire.h>
#include <Adafruit_VL53L0X.h>
#include <Adafruit_MPR121.h>

const uint8_t PIN_ENC_A = 2;
const uint8_t PIN_ENC_B = 3;

Adafruit_VL53L0X lox;
Adafruit_MPR121 cap;
bool hasLox = false, hasCap = false;

volatile long encCount = 0;
volatile uint8_t encState = 0;

// 四相位查表：正轉 +1、反轉 -1、雜訊 0
const int8_t ENC_TABLE[16] = {0, -1, 1, 0, 1, 0, 0, -1, -1, 0, 0, 1, 0, 1, -1, 0};

void encISR() {
  encState = ((encState << 2) | (digitalRead(PIN_ENC_A) << 1) | digitalRead(PIN_ENC_B)) & 0x0F;
  encCount += ENC_TABLE[encState];
}

uint16_t dist = 9999;
uint16_t distFilt = 9999;
unsigned long lastSend = 0;

void setup() {
  Serial.begin(115200);
  Wire.begin();

  pinMode(PIN_ENC_A, INPUT_PULLUP);
  pinMode(PIN_ENC_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_A), encISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_B), encISR, CHANGE);

  hasLox = lox.begin();
  if (hasLox) {
    lox.startRangeContinuous(33);
  } else {
    Serial.println("# 找不到 VL53L0X，請檢查 SDA/SCL/電源");
  }

  hasCap = cap.begin(0x5A);
  if (hasCap) {
    cap.setThresholds(12, 6);   // 觸碰／放開門檻，誤觸太多就調高，摸不到就調低
  } else {
    Serial.println("# 找不到 MPR121，請檢查 SDA/SCL/電源");
  }
}

void loop() {
  if (hasLox && lox.isRangeComplete()) {
    uint16_t r = lox.readRangeResult();
    dist = (r == 0 || r > 2000) ? 9999 : r;       // 超出量測範圍視為沒人
    // 簡單濾波，避免數值跳動
    distFilt = (dist == 9999 || distFilt == 9999) ? dist : (distFilt * 3 + dist) / 4;
  }

  unsigned long now = millis();
  if (now - lastSend >= 33) {
    lastSend = now;
    uint16_t touched = hasCap ? cap.touched() : 0;
    noInterrupts();
    long e = encCount;
    interrupts();

    Serial.print("D:");  Serial.print(hasLox ? distFilt : 9999);
    Serial.print(",T:"); Serial.print(touched);
    Serial.print(",E:"); Serial.println(e);
  }
}
