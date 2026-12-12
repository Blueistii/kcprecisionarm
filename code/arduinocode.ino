#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>


#define N 8   // PCA9685 channels 0-7: thumb, index, middle, ring, pinky, roll, pitch, yaw

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);

//                T     I     M     R     P    roll  pitch yaw
int stopUs[N] = {1470, 1430, 1460, 1490, 1440, 1500, 1500, 1500};   // neutral per channel
const int RANGE_US = 500;
const int AUTO_SPEED = 40;
unsigned long runMs = 1000;   // how long each manual command runs

unsigned long lastStreamMs = 0;
bool streaming = false;

void setSpeed(int ch, int speed) {
  speed = constrain(speed, -100, 100);
  pwm.writeMicroseconds(ch, stopUs[ch] + (speed * RANGE_US) / 100);
}

void stopAll() {
NEW SKETCH

  for (int i = 0; i < N; i++) setSpeed(i, 0);
}

void clearInput() {
  while (Serial.available()) Serial.read();
}

void autoTest() {
  for (int ch = 0; ch < N; ch++) {
    Serial.print("Channel ");
    Serial.print(ch);
    Serial.println(" forward");
    setSpeed(ch, AUTO_SPEED);
    delay(1000);
    setSpeed(ch, 0);
    delay(500);
    Serial.print("Channel ");
    Serial.print(ch);
    Serial.println(" reverse");
    setSpeed(ch, -AUTO_SPEED);
    delay(1000);
    setSpeed(ch, 0);
    delay(500);
  }
  Serial.println("Auto test done");
}

void printNeutrals() {
  Serial.print("Neutrals: ");
  for (int i = 0; i < N; i++) {
    Serial.print(stopUs[i]);
    Serial.print(i < N - 1 ? ", " : "\n");
  }
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(10);
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);
  stopAll();
  delay(1500);
  Serial.println();
  Serial.println("Servo tester, channels 0-7");
  Serial.println("  <ch>,<speed>   run a channel, e.g. 5,40 or 5,-40");
  Serial.println("  a              auto test every channel both ways");
  Serial.println("  s              stop all");
  Serial.println("  n<ch>,<us>     set neutral, e.g. n5,1490");
  Serial.println("  t<ms>          run time for manual commands");
  Serial.println("  p              print neutrals");
  Serial.println("  8 comma-separated speeds = streaming frame from Python");
}

void loop() {
  if (Serial.available()) {
    String input = Serial.readStringUntil('\n');
    input.trim();
    if (input.length() == 0) return;

    // streaming frame from Python: N comma-separated speeds
    int commas = 0;
    for (unsigned int i = 0; i < input.length(); i++) if (input[i] == ',') commas++;
    if (commas == N - 1) {
      int start = 0;
      for (int ch = 0; ch < N; ch++) {
        int comma = input.indexOf(',', start);
        String tok = (comma < 0) ? input.substring(start) : input.substring(start, comma);
        setSpeed(ch, tok.toInt());
        start = comma + 1;
      }
      lastStreamMs = millis();
      streaming = true;
      return;
    }

    char c = input.charAt(0);

    if (input == "a") {
      autoTest();
    } else if (input == "s") {
      stopAll();
      Serial.println("Stopped");
    } else if (input == "p") {
      printNeutrals();
    } else if (c == 't') {
      runMs = input.substring(1).toInt();
      Serial.print("Run time ");
      Serial.println(runMs);
    } else if (c == 'n') {
      int comma = input.indexOf(',');
      if (comma < 0) return;
      int ch = input.substring(1, comma).toInt();
      int us = input.substring(comma + 1).toInt();
      if (ch < 0 || ch >= N) return;
      stopUs[ch] = us;
      setSpeed(ch, 0);
      Serial.print("Channel ");
      Serial.print(ch);
      Serial.print(" neutral ");
      Serial.println(us);
    } else {
      int comma = input.indexOf(',');
      if (comma < 0) return;
      int ch = input.substring(0, comma).toInt();
      int speed = input.substring(comma + 1).toInt();
      if (ch < 0 || ch >= N) return;
      Serial.print("Channel ");
      Serial.print(ch);
      Serial.print(" speed ");
      Serial.println(speed);
      setSpeed(ch, speed);
      delay(runMs);
      setSpeed(ch, 0);
      clearInput();
      Serial.println("Done");
    }
    clearInput();
  }

  // failsafe: stop everything if Python goes quiet
  if (streaming && millis() - lastStreamMs > 500) {
    stopAll();
    streaming = false;
  }
}
