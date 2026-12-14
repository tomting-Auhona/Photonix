
import serial
import time

arduino = serial.Serial("COM5", 9600, timeout=1)
time.sleep(2)

print("PHOTONIX HARDWARE READY")
print("-----------------------")
print("1-8 : Green directional LED")
print("a-h : Purple memory LED")
print("S   : Searching")
print("N   : Not found")
print("0   : Lights off")
print("P 90 90 : Servo angles")
print("Q   : Quit")

try:
    while True:
        command = input("\nCommand: ").strip()

        if command.lower() == "q":
            break

        if command.upper().startswith("P "):
            try:
                _, pan, tilt = command.split()
                pan, tilt = int(pan), int(tilt)

                if not (45 <= pan <= 135 and
                        45 <= tilt <= 135):
                    print("Use angles from 45 to 135.")
                    continue

                command = f"P {pan} {tilt}\n"

            except ValueError:
                print("Example: P 90 135")
                continue

        elif command not in "012345678abcdefghSN" \
                or len(command) != 1:
            print("Invalid command")
            continue

        arduino.write(command.encode("ascii"))
        print("Sent:", command.strip())

finally:
    arduino.write(b"0")
    arduino.close()