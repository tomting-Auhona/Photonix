
import cv2
import numpy as np
import time
from pathlib import Path
from ai_edge_litert.interpreter import Interpreter

# Model paths
BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models" / "teachable_machine"

# Load trained model
interpreter = Interpreter(
    model_path=str(MODEL_DIR / "model_unquant.tflite"),
    num_threads=2
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

labels = [
    line.strip().split(" ", 1)[1]
    for line in (MODEL_DIR / "labels.txt")
    .read_text(encoding="utf-8").splitlines()
    if line.strip()
]

print("Model loaded successfully!")
print("Input:", input_details["shape"])
print("Output:", output_details["shape"])
print("Classes:", labels)

# Webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

try:
    while True:

        ok, frame = cap.read()

        if not ok:
            break

        h, w = frame.shape[:2]

        # Central region for testing individual objects
        size = int(min(h, w) * 0.65)

        x1 = (w - size) // 2
        y1 = (h - size) // 2
        x2 = x1 + size
        y2 = y1 + size

        crop = frame[y1:y2, x1:x2]

        # Prepare image for Teachable Machine
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        image = cv2.resize(
            rgb, (224, 224)
        ).astype(np.float32)

        image = (image / 127.5) - 1.0
        image = np.expand_dims(image, axis=0)

        # Run classification
        start = time.perf_counter()

        interpreter.set_tensor(
            input_details["index"], image
        )

        interpreter.invoke()

        scores = interpreter.get_tensor(
            output_details["index"]
        )[0]

        elapsed = time.perf_counter() - start

        top3 = np.argsort(scores)[::-1][:3]

        best = top3[0]
        confidence = float(scores[best])
        name = labels[best]

        if confidence < 0.75:
            name = "Uncertain"

        color = (0, 255, 0)

        if name.lower() in ["uncertain", "empty surface"]:
            color = (0, 200, 255)

        display = frame.copy()

        cv2.rectangle(
            display, (x1, y1), (x2, y2), color, 2
        )

        cv2.rectangle(
            display, (0, 0), (w, 160), (20, 20, 20), -1
        )

        cv2.putText(
            display,
            f"Teachable Machine | {elapsed * 1000:.1f} ms",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )

        cv2.putText(
            display,
            f"Prediction: {name} {confidence:.0%}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, color, 2
        )

        for rank, index in enumerate(top3):

            cv2.putText(
                display,
                f"{labels[index]}: {scores[index]:.1%}",
                (15, 95 + rank * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1
            )

        cv2.putText(
            display,
            "Place one object inside the box | ESC to exit",
            (15, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 255, 255), 2
        )

        cv2.imshow(
            "Photonix | Teachable Machine Test",
            display
        )

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()