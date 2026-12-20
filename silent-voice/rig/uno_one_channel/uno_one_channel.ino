const uint8_t PIN = A0;
const uint32_t PERIOD_US = 1000;

void setup() {
  Serial.begin(250000);
}

void loop() {
  static uint32_t next = micros();
  static uint8_t count = 0;
  while ((int32_t)(micros() - next) < 0) {}
  next += PERIOD_US;

  uint16_t v = analogRead(PIN);
  uint8_t frame[3];
  frame[0] = 0x80 | (count++ & 0x7F);
  frame[1] = v >> 5;
  frame[2] = v & 0x1F;
  Serial.write(frame, sizeof(frame));
}
