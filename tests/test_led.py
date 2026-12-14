import serial
import time

arduino = serial.Serial("COM5", 9600, timeout=1)
time.sleep(2)

try:
    while True:
        command = input("Enter command: ").strip()

        if command == "exit":
            break

        arduino.write(command.encode())

finally:
    arduino.write(b"0")
    arduino.close()