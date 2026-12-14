#include <Servo.h>
#include <Adafruit_NeoPixel.h>

// PHOTONIX HARDWARE CONTROLLER

#define RED_PIN 2
#define YELLOW_PIN 3
#define GREEN_PIN 4

#define LED_PIN 6
#define LED_COUNT 8

#define PAN_PIN 9
#define TILT_PIN 10

Adafruit_NeoPixel strip(
  LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800
);

Servo panServo;
Servo tiltServo;

String servoCommand = "";
bool receivingServo = false;
bool overflowed = false;

// TRAFFIC LIGHT CONTROL

void traffic(bool red, bool yellow, bool green) {
  digitalWrite(RED_PIN, red);
  digitalWrite(YELLOW_PIN, yellow);
  digitalWrite(GREEN_PIN, green);
}

// NEOPIXEL AND STATUS CONTROL

void updateLights(char command) {
  strip.clear();

  // All lights off
  if (command == '0') {
    traffic(false, false, false);
  }

  // Object currently visible: ALL 8 GREEN
  else if (command >= '1' && command <= '8') {
    strip.fill(strip.Color(0, 255, 0));
    traffic(false, false, true);
  }

  // Last remembered location: ALL 8 PURPLE
  else if (command >= 'a' && command <= 'h') {
    strip.fill(strip.Color(180, 0, 255));
    traffic(false, true, false);
  }

  // Searching and calibration: ALL 8 BLUE
  else if (command == 'S') {
    strip.fill(strip.Color(0, 0, 255));
    traffic(false, true, false);
  }

  // Object not found
  else if (command == 'N') {
    traffic(true, false, false);
  }

  strip.show();
}

// SERVO CONTROL

void updateServos(String command) {
  int pan, tilt;
  char extra;

  if (sscanf(command.c_str(),
             "P %d %d %c",
             &pan, &tilt, &extra) == 2) {

    if (pan >= 45 && pan <= 135 &&
        tilt >= 45 && tilt <= 135) {

      panServo.write(pan);
      tiltServo.write(tilt);
    }
  }
}

void setup() {
  Serial.begin(9600);

  pinMode(RED_PIN, OUTPUT);
  pinMode(YELLOW_PIN, OUTPUT);
  pinMode(GREEN_PIN, OUTPUT);

  strip.begin();
  strip.setBrightness(20);

  updateLights('0');

  panServo.attach(PAN_PIN);
  tiltServo.attach(TILT_PIN);

  panServo.write(90);
  tiltServo.write(90);

  servoCommand.reserve(32);
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();

    if (receivingServo) {

      if (c == '\n') {

        if (!overflowed) {
          updateServos(servoCommand);
        }

        servoCommand = "";
        receivingServo = false;
        overflowed = false;
      }

      else if (c != '\r') {

        if (servoCommand.length() < 31) {
          servoCommand += c;
        } else {
          overflowed = true;
        }
      }
    }

    else if (c == 'P') {
      receivingServo = true;
      servoCommand = "P";
      overflowed = false;
    }

    else if (c == '0' || c == 'S' || c == 'N' ||
             (c >= '1' && c <= '8') ||
             (c >= 'a' && c <= 'h')) {

      updateLights(c);
    }
  }
}