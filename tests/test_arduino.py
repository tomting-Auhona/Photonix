
import serial
import time
from serial.tools import list_ports

print("Available ports:")

for port in list_ports.comports():
    print(port.device, "-", port.description)

PORT = input("Enter Arduino COM port: ").strip().upper()

arduino = serial.Serial(PORT, 9600, timeout=2)

time.sleep(2)

print("\nArduino connected successfully!")
print("1 = LED ON")
print("0 = LED OFF")
print("q = Exit")

try:
    while True:

        command = input("\nEnter command: ").strip()

        if command == "q":
            break

        if command in ["1", "0"]:

            arduino.write(command.encode())

            response = arduino.readline().decode().strip()

            print("Arduino:", response or "No response")

        else:
            print("Invalid command")

finally:
    arduino.write(b"0")
    arduino.close()
    print("Arduino disconnected")