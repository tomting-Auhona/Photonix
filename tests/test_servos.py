
import serial
import time

PORT = input("Enter Arduino COM port: ").strip()

arduino = serial.Serial(PORT, 115200, timeout=2)
time.sleep(2)

arduino.reset_input_buffer()

print("Photonix Servo Controller Ready!")
print("Enter pan and tilt angles between 45 and 135.")
print("Example: 90 135")
print("Enter Q to quit.")

try:
    while True:
        command = input("\nPan Tilt: ").strip()

        if command.lower() == "q":
            break

        try:
            pan, tilt = map(int, command.split())

            if not (45 <= pan <= 135 and 45 <= tilt <= 135):
                print("Angles must be between 45 and 135.")
                continue

            message = f"P {pan} {tilt}\n"
            arduino.write(message.encode())

            response = arduino.readline().decode(
                errors="replace"
            ).strip()

            print(response or "No Arduino response")

        except ValueError:
            print("Enter two numbers, e.g. 90 90")

finally:
    arduino.close()