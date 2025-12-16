
#define LED 7
int count = 0;

void setup() {
  Serial.begin(9600);
  pinMode(LED, OUTPUT);
}

void loop() {
  if (Serial.available() > 0) {
    count = Serial.read() - '0';

    if (count > 10) {
      digitalWrite(LED, LOW);  // Light OFF
    } else {
      digitalWrite(LED, HIGH); // Light ON
    }
  }
}