
from pathlib import Path
import sherpa_onnx
import sounddevice as sd
import time
import sys

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent
MODEL = BASE / "models" / "typhoon"

SAMPLE_RATE = 16000
DURATION = 5

print("Loading Typhoon AI...")

recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=str(MODEL / "encoder.int8.onnx"),
    decoder=str(MODEL / "decoder.int8.onnx"),
    joiner=str(MODEL / "joiner.int8.onnx"),
    tokens=str(MODEL / "tokens.txt"),
    num_threads=2,
    sample_rate=16000,
    feature_dim=80,
    decoding_method="greedy_search",
    model_type="nemo_transducer",
    provider="cpu"
)

print("Typhoon is ready!")

while True:
    command = input("\nPress ENTER to speak or Q to quit: ")

    if command.lower() == "q":
        break

    print("Listening... Speak Thai now!")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    print("Processing...")

    start = time.perf_counter()

    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, audio.flatten())
    recognizer.decode_stream(stream)

    text = stream.result.text
    elapsed = time.perf_counter() - start

    print("Recognized:", text)
    print(f"Processing time: {elapsed:.2f} seconds")