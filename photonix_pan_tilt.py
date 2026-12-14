import os
import cv2
import time
import re
import json
import queue
import threading
import traceback
import subprocess
import numpy as np

from pathlib import Path

# ==========================================
# PHOTONIX V1.2.2 - CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

YOLO_PATH = BASE / "yoloe-26s-seg.pt"
TM_DIR = BASE / "models" / "teachable_machine"
VOSK_PATH = BASE / "models" / "vosk-model-small-en-us-0.15"

CAMERA_INDEX = 0

ARDUINO_PORT = "COM5"
ARDUINO_BAUD = 9600
LED_REVERSED = False

YOLO_CONF = 0.18
TM_CONF = 0.88
TM_MARGIN = 0.18

MEMORY_SECONDS = 600
LABEL_CONFIRMATIONS = 3
WAKE_TIMEOUT = 8

WINDOW = "Photonix V1.2.2 | Spatial Intelligence + LED Guidance"

cv2.setNumThreads(1)

# ==========================================
# OBJECT VOCABULARY
# ==========================================

GROUPS = {
    "keys": "key|keys|keyring|keychain|bunch of keys|metal keys",
    "glasses": "eyeglasses|glasses|spectacles|reading glasses|prescription glasses",
    "scissors": "scissors",
    "hair clips": "hair clip|hair clips|claw clip|hair claw clip|plastic hair clip|hair accessory|hair clamp",
    "lipstick": "lipstick|lip balm|lip gloss",
    "headphones": "headphones|headphone|earphones|headset",
    "remote": "remote control|remote|remotes|air conditioner remote|TV remote",
    "notebook": "notebook|book",
    "phone": "cell phone|phone|smartphone|mobile phone",
    "keyboard": "keyboard",
    "purse": "purse|handbag|wallet",
    "bottle": "medicine bottle|bottle|pill bottle|medicine bottles",
    "pen": "pen|highlighter|pencil|marker",
    "mouse": "computer mouse|mouse",
    "laptop": "laptop",
    "calculator": "calculator",
    "cup": "cup|mug",
    "charger": "charger|power adapter",
    "watch": "watch|wristwatch",
    "spoon": "spoon",
    "ruler": "ruler",
    "usb cable": "USB cable",
    "stapler": "stapler",
    "eraser": "eraser"
}

CLASSES = list(dict.fromkeys(
    word
    for words in GROUPS.values()
    for word in words.split("|")
))

ALIASES = {}

for name, words in GROUPS.items():
    for word in words.split("|") + [name]:
        ALIASES[word.lower()] = name

ALIASES.update({
    "lip balm/lipstick": "lipstick",
    "notebook/book": "notebook",
    "medicines bottles/bottles": "bottle",
    "pen/highlighter": "pen",
    "empty surface": "empty surface",
    "hairclip": "hair clips",
    "hairclips": "hair clips",
    "clips": "hair clips",
    "books": "notebook",
    "pens": "pen"
})

CONFUSING = {
    "keys",
    "glasses",
    "scissors",
    "hair clips"
}


def canonical(name):
    name = name.lower().strip()
    return ALIASES.get(name, name)


# ==========================================
# WAKE WORD VOCABULARY
# ==========================================

WAKE_WORDS = [
    "photonix",
    "photonics",
    "photo nix",
    "photo nicks",
    "photo mix",
    "photo next",
    "photon x",
    "photon nix",
    "photon ix"
]

WAKE_PATTERN = re.compile(
    r"^(?:hey\s+)?(?:"
    + "|".join(
        re.escape(word)
        for word in sorted(
            WAKE_WORDS, key=len, reverse=True
        )
    )
    + r")\b"
)


def clean_text(text):
    text = re.sub(
        r"[^a-z0-9 ]", " ", text.lower()
    )
    return " ".join(text.split())


def wake_match(text):
    return WAKE_PATTERN.search(clean_text(text))


def parse_command(text):

    text = clean_text(text)
    text = re.sub(r"\b(pin|pins|pens)\b", "pen", text)

    for alias in sorted(
        ALIASES, key=len, reverse=True
    ):

        if re.search(
            r"\b" + re.escape(alias) + r"\b",
            text
        ):

            name = ALIASES[alias]

            if name != "empty surface":
                return name

    return None


# ==========================================
# SHARED STATE
# ==========================================

lock = threading.Lock()

stop = threading.Event()
mic_muted = threading.Event()
thai_request = threading.Event()

commands = queue.Queue()
speech = queue.Queue()
results = queue.Queue()

latest_frame = None

ai_status = "Loading recognition models..."
voice_status = "Loading voice assistant..."

search_request = 0
memory_epoch = 0

tracks = {}
next_id = 1


# ==========================================
# CAMERA
# ==========================================

def open_camera():

    indices = list(dict.fromkeys(
        [CAMERA_INDEX, 0, 1, 2, 3]
    ))

    for index in indices:

        for backend in [
            cv2.CAP_DSHOW,
            cv2.CAP_MSMF,
            cv2.CAP_ANY
        ]:

            cap = cv2.VideoCapture(index, backend)

            if cap.isOpened():

                cap.set(
                    cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*"MJPG")
                )

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)

                ok, frame = cap.read()

                if ok and frame is not None:
                    print("Camera connected:", index)
                    return cap

            cap.release()

    raise RuntimeError("No working webcam found")


# ==========================================
# GEOMETRY
# ==========================================

def center(box):

    x1, y1, x2, y2 = box

    return (
        (x1+x2)//2,
        (y1+y2)//2
    )


def area(box):

    return (
        max(0, box[2]-box[0])
        * max(0, box[3]-box[1])
    )


def intersection(a, b):

    return (
        max(0, min(a[2], b[2])-max(a[0], b[0]))
        *
        max(0, min(a[3], b[3])-max(a[1], b[1]))
    )


def iou(a, b):

    inter = intersection(a, b)

    return inter / max(
        1, area(a)+area(b)-inter
    )


def distance(a, b):

    ax, ay = center(a)
    bx, by = center(b)

    return float(np.hypot(ax-bx, ay-by))


# ==========================================
# TEACHABLE MACHINE CLASSIFIER
# ==========================================

class TeachableClassifier:

    def __init__(self):

        from ai_edge_litert.interpreter import Interpreter

        self.model = Interpreter(
            model_path=str(
                TM_DIR / "model_unquant.tflite"
            ),
            num_threads=2
        )

        self.model.allocate_tensors()

        self.input = self.model.get_input_details()[0]
        self.output = self.model.get_output_details()[0]

        self.labels = [
            canonical(line.strip().split(" ", 1)[1])
            for line in
            (TM_DIR / "labels.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]

        print("TM loaded:", self.labels)

    def infer(self, crop):

        rgb = cv2.cvtColor(
            crop, cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            rgb, (224, 224)
        ).astype(np.float32)

        image = image / 127.5 - 1.0

        self.model.set_tensor(
            self.input["index"],
            image[None, ...]
        )

        self.model.invoke()

        return self.model.get_tensor(
            self.output["index"]
        )[0].copy()

    def square_crop(self, crop):

        h, w = crop.shape[:2]
        size = max(h, w)

        top = (size-h)//2
        bottom = size-h-top

        left = (size-w)//2
        right = size-w-left

        return cv2.copyMakeBorder(
            crop,
            top, bottom, left, right,
            cv2.BORDER_REPLICATE
        )

    def predict(self, frame, box, yolo_name):

        h, w = frame.shape[:2]

        x1, y1, x2, y2 = box

        bw = x2-x1
        bh = y2-y1

        pad = max(
            2, int(max(bw, bh)*0.05)
        )

        crop = frame[
            max(0, y1-pad):min(h, y2+pad),
            max(0, x1-pad):min(w, x2+pad)
        ]

        if crop.size == 0:
            return None, 0.0, 0.0, False

        scores1 = self.infer(
            self.square_crop(crop)
        )

        best1 = int(np.argmax(scores1))

        name1 = self.labels[best1]

        scores = scores1
        agreement = True

        if (
            yolo_name in CONFUSING
            or name1 in CONFUSING
            or name1 != yolo_name
        ):

            cx, cy = center(box)

            side = int(max(bw, bh)*1.20)
            half = max(1, side//2)

            context = frame[
                max(0, cy-half):min(h, cy+half),
                max(0, cx-half):min(w, cx+half)
            ]

            if context.size:

                scores2 = self.infer(
                    self.square_crop(context)
                )

                best2 = int(np.argmax(scores2))

                agreement = best1 == best2

                scores = (scores1+scores2)/2

        order = np.argsort(scores)[::-1]

        best = int(order[0])
        second = int(order[1])

        return (
            self.labels[best],
            float(scores[best]),
            float(scores[best]-scores[second]),
            agreement
        )


# ==========================================
# DUPLICATE DETECTION FILTER
# ==========================================

def remove_duplicates(detections):

    def priority(det):

        return (
            det["source"] == "YOLO+TM",
            det["source"] == "TM",
            det["score"]
        )

    accepted = []

    for det in sorted(
        detections,
        key=priority,
        reverse=True
    ):

        duplicate = False

        for old in accepted:

            a = det["box"]
            b = old["box"]

            overlap = iou(a, b)

            containment = intersection(a, b)/max(
                1, min(area(a), area(b))
            )

            ratio = min(area(a), area(b))/max(
                1, max(area(a), area(b))
            )

            same = det["name"] == old["name"]

            confusing = (
                det["name"] in CONFUSING
                and old["name"] in CONFUSING
            )

            if (
                overlap > 0.68
                or (same and overlap > 0.42)
                or (
                    (same or confusing)
                    and containment > 0.88
                    and ratio > 0.35
                )
            ):

                duplicate = True
                break

        if not duplicate:
            accepted.append(det)

    return accepted


# ==========================================
# YOLOE + TM + SAHI ENGINE
# ==========================================

def ai_worker():

    global ai_status

    try:

        import torch

        from sahi import AutoDetectionModel

        from sahi.predict import (
            get_prediction,
            get_sliced_prediction
        )

        torch.set_num_threads(
            min(4, os.cpu_count() or 1)
        )

        classifier = TeachableClassifier()

        ai_status = "Loading YOLOE..."

        detector = AutoDetectionModel.from_pretrained(
            model_type="yoloe",
            model_path=str(YOLO_PATH),
            confidence_threshold=YOLO_CONF,
            device="cpu",
            image_size=640,
            category_mapping={
                str(i): name
                for i, name in enumerate(CLASSES)
            }
        )

        detector.model.set_classes(
            CLASSES,
            detector.model.get_text_pe(CLASSES)
        )

        ai_status = "Recognition ready"

        print("YOLOE + TM + SAHI ready")

        last_stamp = None
        completed_search = 0

        while not stop.is_set():

            with lock:
                job = latest_frame
                requested_search = search_request

            if job is None or job[1] == last_stamp:
                stop.wait(0.01)
                continue

            frame, stamp, epoch, roi = job

            last_stamp = stamp

            rx, ry, rw, rh = roi

            workspace = frame[
                ry:ry+rh,
                rx:rx+rw
            ]

            rgb = cv2.cvtColor(
                workspace, cv2.COLOR_BGR2RGB
            )

            start = time.perf_counter()
            search_id = 0

            if requested_search > completed_search:

                completed_search = requested_search
                search_id = requested_search

                ai_status = "SAHI deep search..."

                try:

                    result = get_sliced_prediction(
                        rgb,
                        detector,
                        slice_height=512,
                        slice_width=512,
                        overlap_height_ratio=0.20,
                        overlap_width_ratio=0.20,
                        verbose=0
                    )

                    mode = "SAHI"

                except Exception:

                    traceback.print_exc()

                    result = get_prediction(
                        rgb, detector, verbose=0
                    )

                    mode = "SAHI failed"

            else:

                result = get_prediction(
                    rgb, detector, verbose=0
                )

                mode = "YOLOE"

            detections = []

            predictions = sorted(
                result.object_prediction_list,
                key=lambda p: p.score.value,
                reverse=True
            )[:35]

            for pred in predictions:

                x1, y1, x2, y2 = map(
                    int, pred.bbox.to_xyxy()
                )

                x1 = max(0, min(rw, x1))
                x2 = max(0, min(rw, x2))
                y1 = max(0, min(rh, y1))
                y2 = max(0, min(rh, y2))

                if x2-x1 < 10 or y2-y1 < 10:
                    continue

                box = (
                    x1+rx, y1+ry,
                    x2+rx, y2+ry
                )

                yolo_name = canonical(
                    pred.category.name
                )

                yolo_score = float(
                    pred.score.value
                )

                name = yolo_name
                score = yolo_score
                source = "YOLO"

                (
                    tm_name,
                    tm_score,
                    margin,
                    agreement

                ) = classifier.predict(
                    frame, box, yolo_name
                )

                if (
                    tm_name == "empty surface"
                    and tm_score >= 0.90
                    and agreement
                    and yolo_score < 0.40
                ):
                    continue

                difficult_pair = (
                    yolo_name in CONFUSING
                    and tm_name in CONFUSING
                )

                threshold = (
                    0.80 if difficult_pair
                    else TM_CONF
                )

                required_margin = (
                    0.15 if difficult_pair
                    else TM_MARGIN
                )

                tm_reliable = (
                    tm_name is not None
                    and tm_name != "empty surface"
                    and tm_score >= threshold
                    and margin >= required_margin
                    and agreement
                )

                if tm_reliable:

                    if tm_name == yolo_name:

                        source = "YOLO+TM"

                    elif (
                        difficult_pair
                        or yolo_score < 0.60
                    ):

                        name = tm_name
                        score = tm_score
                        source = "TM"

                if yolo_score < 0.25 and source == "YOLO":
                    continue

                detections.append({
                    "name": name,
                    "box": box,
                    "score": score,
                    "source": source,
                    "yolo_name": yolo_name,
                    "yolo_score": yolo_score,
                    "tm_name": tm_name,
                    "tm_score": tm_score,
                    "agreement": agreement
                })

            detections = remove_duplicates(
                detections
            )

            elapsed = time.perf_counter()-start

            results.put((
                detections,
                stamp,
                elapsed,
                mode,
                epoch,
                search_id
            ))

            ai_status = "Recognition ready"

    except Exception as e:

        ai_status = f"AI error: {type(e).__name__}"
        traceback.print_exc()


# ==========================================
# TRACKING AND SPATIAL MEMORY
# ==========================================

def update_memory(detections, stamp, mode):

    global next_id

    matches = []

    used_tracks = set()
    used_detections = set()

    for i, det in enumerate(detections):

        for tid, obj in tracks.items():

            gap = stamp-obj["last_seen"]

            overlap = iou(
                det["box"], obj["box"]
            )

            dist = distance(
                det["box"], obj["box"]
            )

            same = det["name"] == obj["name"]

            confusing = (
                det["name"] in CONFUSING
                and obj["name"] in CONFUSING
            )

            ratio = min(
                area(det["box"]), area(obj["box"])
            ) / max(
                1, max(area(det["box"]), area(obj["box"]))
            )

            if gap < 3:

                valid = (
                    (
                        same
                        and (overlap > 0.15 or dist < 90)
                    )
                    or (
                        confusing
                        and overlap > 0.50
                        and ratio > 0.55
                    )
                )

            else:

                valid = (
                    same
                    and gap < MEMORY_SECONDS
                    and (overlap > 0.25 or dist < 50)
                )

            if valid:

                quality = (
                    overlap*3
                    + (0.6 if same else 0)
                    - dist/300
                    - min(gap, 10)*0.03
                )

                matches.append(
                    (quality, i, tid)
                )

    matches.sort(reverse=True)

    for _, i, tid in matches:

        if i in used_detections or tid in used_tracks:
            continue

        det = detections[i]
        obj = tracks[tid]

        new_name = det["name"]
        previous_name = obj["name"]

        if new_name == obj["name"]:

            obj["pending_name"] = None
            obj["label_votes"] = 0

        else:

            if obj["pending_name"] == new_name:
                obj["label_votes"] += 1
            else:
                obj["pending_name"] = new_name
                obj["label_votes"] = 1

            required = (
                2 if det["source"] == "TM"
                else LABEL_CONFIRMATIONS
            )

            if obj["label_votes"] >= required:

                obj["name"] = new_name
                obj["pending_name"] = None
                obj["label_votes"] = 0

        if obj["name"] == new_name:

            obj["score"] = det["score"]
            obj["source"] = det["source"]

        obj["box"] = det["box"]

        obj["yolo_name"] = det["yolo_name"]
        obj["yolo_score"] = det["yolo_score"]

        obj["tm_name"] = det["tm_name"]
        obj["tm_score"] = det["tm_score"]
        obj["agreement"] = det["agreement"]

        obj["last_seen"] = stamp

        if obj["missed"] or new_name != previous_name:
            obj["hits"] = 0

        obj["missed"] = 0
        if new_name == obj["name"]:
            obj["hits"] += 1

        if obj["hits"] >= 3:
            obj["confirmed"] = True

        used_tracks.add(tid)
        used_detections.add(i)

    for i, det in enumerate(detections):

        if i in used_detections:
            continue

        tid = next_id
        next_id += 1

        tracks[tid] = {
            **det,

            "hits": 1,
            "missed": 0,

            "last_seen": stamp,

            "pending_name": None,
            "label_votes": 0,

            "confirmed": (
                mode == "SAHI"
                and (
                    det["score"] >= 0.70
                    or det["source"] != "YOLO"
                )
            )
        }

        used_tracks.add(tid)

    for tid, obj in tracks.items():

        if tid not in used_tracks:
            obj["missed"] += 1

    for tid in list(tracks):

        obj = tracks[tid]
        age = stamp-obj["last_seen"]

        if (
            age > MEMORY_SECONDS
            or (
                not obj["confirmed"]
                and obj["missed"] >= 2
            )
        ):
            del tracks[tid]


def visible(obj):

    return (
        obj["missed"] < 2
        and time.monotonic()-obj["last_seen"] < 2.5
    )


def fresh(obj):

    return (
        obj["missed"] == 0
        and obj["hits"] >= 3
        and time.monotonic()-obj["last_seen"] < 2.5
    )


def find_object(name):

    candidates = [
        obj for obj in tracks.values()

        if (
            obj["name"] == name
            and obj["confirmed"]
            and time.monotonic()-obj["last_seen"]
            < MEMORY_SECONDS
        )
    ]

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda obj: (
            fresh(obj),
            obj["last_seen"],
            obj["score"]
        )
    )


def request_search():

    global search_request

    with lock:

        search_request += 1

        return search_request


def respond(message):

    print("Photonix:", message)

    speech.put(message)

    return message


# ==========================================
# WINDOWS SPEECH ENGINE
# ==========================================

def speak_windows(message):

    script = """
    $ErrorActionPreference = 'Stop'

    Add-Type -AssemblyName System.Speech

    $voice = New-Object System.Speech.Synthesis.SpeechSynthesizer

    try {
        $voice.Rate = 0
        $voice.Volume = 100
        $voice.SetOutputToDefaultAudioDevice()

        $message = [Console]::In.ReadToEnd()

        $voice.Speak($message)
    }
    finally {
        $voice.Dispose()
    }
    """

    print("Speaking:", message)

    try:

        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script
            ],
            input=message,
            text=True,
            capture_output=True,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=30
        )

        print("Speech completed successfully.")

        return True

    except subprocess.CalledProcessError as e:

        print("Windows speech error:")
        print(e.stderr)

        return False

    except Exception as e:

        print("Speech error:", e)

        return False


# ==========================================
# ALWAYS-ON OFFLINE VOICE ASSISTANT
# ==========================================

def voice_worker():

    global voice_status

    audio = None
    model = None
    stream = None

    try:

        import pyaudio

        from vosk import (
            Model,
            KaldiRecognizer,
            SetLogLevel
        )

        SetLogLevel(-1)

        model = Model(str(VOSK_PATH))

        audio = pyaudio.PyAudio()

    except Exception:

        voice_status = "Voice unavailable | Use T"
        traceback.print_exc()

    def close_stream():

        nonlocal stream

        if stream is not None:

            try:
                stream.stop_stream()
            except Exception:
                pass

            stream.close()
            stream = None

    def open_stream():

        nonlocal stream

        for rate in dict.fromkeys([
            16000,
            int(
                audio.get_default_input_device_info()
                ["defaultSampleRate"]
            )
        ]):

            try:

                stream = audio.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=rate,
                    input=True,
                    frames_per_buffer=1600
                )

                return rate

            except OSError:
                continue

        raise RuntimeError("Cannot open microphone")

    recognizer = None
    wake_recognizer = None

    armed_until = 0
    wake_latched = False

    partial_hits = 0

    try:

        while not stop.is_set():

            try:
                message = speech.get_nowait()
            except queue.Empty:
                message = None

            if message is not None:

                close_stream()

                voice_status = "Speaking..."

                armed_until = 0
                wake_latched = False

                speak_windows(message)

                stop.wait(0.25)

            if model is None:

                stop.wait(0.05)
                continue

            if mic_muted.is_set():

                close_stream()

                voice_status = "Microphone muted"

                armed_until = 0
                wake_latched = False

                stop.wait(0.1)
                continue

            if stream is None:

                try:

                    rate = open_stream()

                    recognizer = KaldiRecognizer(
                        model, rate
                    )

                    wake_recognizer = KaldiRecognizer(
                        model,
                        rate,
                        json.dumps(
                            WAKE_WORDS + ["[unk]"]
                        )
                    )

                    armed_until = 0
                    wake_latched = False
                    partial_hits = 0

                    voice_status = (
                        "Standby | Say Photonix"
                    )

                    print("Microphone listening")

                except Exception:

                    traceback.print_exc()

                    close_stream()

                    mic_muted.set()

                    voice_status = (
                        "Microphone error | Press M to retry"
                    )

                    continue

            # Thai push-to-talk: reuse the existing microphone stream.
            if thai_request.is_set():
                try:
                    armed_until = 0
                    wake_latched = False
                    partial_hits = 0
                    recognizer.Reset()
                    wake_recognizer.Reset()
                    # Discard buffered English-mode audio before recording.
                    close_stream()
                    rate = open_stream()
                    voice_status = "THAI | Speak now (5 seconds)"
                    print("Thai listening... Speak now!")
                    frames = []
                    remaining = rate * 5
                    while remaining > 0 and not stop.is_set() and not mic_muted.is_set():
                        count = min(1600, remaining)
                        frames.append(stream.read(count, exception_on_overflow=False))
                        remaining -= count
                    close_stream()
                    if stop.is_set() or mic_muted.is_set():
                        continue
                    voice_status = "THAI | Processing..."
                    result = subprocess.run(
                        [str(BASE / ".venv-typhoon" / "Scripts" / "python.exe"),
                         str(BASE / "typhoon_decode.py"), str(rate)],
                        input=b"".join(frames), capture_output=True, timeout=30,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    if result.returncode != 0:
                        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
                    lines = result.stdout.decode("utf-8", errors="replace").splitlines()
                    payload = next(line.split(":", 1)[1] for line in lines
                                   if line.startswith("TYPHOON_RESULT:"))
                    decoded = json.loads(payload)
                    if stop.is_set() or mic_muted.is_set():
                        continue
                    try:
                        print("Typhoon recognized:", decoded["text"])
                    except UnicodeEncodeError:
                        print("Typhoon recognized:", ascii(decoded["text"]))
                    if decoded.get("target") in GROUPS:
                        commands.put(decoded["target"])
                        print("Thai target:", decoded["target"])
                    else:
                        respond("I did not recognize that object. Please try again.")
                except Exception:
                    traceback.print_exc()
                    voice_status = "THAI | Error - see console"
                finally:
                    close_stream()
                    thai_request.clear()
                continue

            try:

                data = stream.read(
                    1600,
                    exception_on_overflow=False
                )

            except Exception:

                close_stream()
                stop.wait(0.5)
                continue

            now = time.monotonic()

            full_final = recognizer.AcceptWaveform(data)

            if full_final:

                text = json.loads(
                    recognizer.Result()
                ).get("text", "")

            else:

                text = json.loads(
                    recognizer.PartialResult()
                ).get("partial", "")

            wake_final = wake_recognizer.AcceptWaveform(
                data
            )

            if wake_final:

                wake_text = json.loads(
                    wake_recognizer.Result()
                ).get("text", "")

            else:

                wake_text = json.loads(
                    wake_recognizer.PartialResult()
                ).get("partial", "")

            full_wake = wake_match(text)

            restricted_wake = wake_match(
                wake_text
            )

            if restricted_wake:
                partial_hits += 1
            else:
                partial_hits = 0

            wake_detected = (
                full_wake is not None
                or (
                    restricted_wake is not None
                    and (wake_final or partial_hits >= 2)
                )
            )

            if wake_detected and not wake_latched:

                armed_until = now+WAKE_TIMEOUT
                wake_latched = True

                voice_status = (
                    "PHOTONIX ACTIVE | Listening..."
                )

                print(
                    "Wake word detected:",
                    wake_text or text
                )

            if armed_until and now > armed_until:

                armed_until = 0
                wake_latched = False

                recognizer.Reset()
                wake_recognizer.Reset()

                voice_status = (
                    "Standby | Say Photonix"
                )

                continue

            if full_final:

                print("Speech:", text)

                if now < armed_until:

                    command_text = clean_text(text)

                    match = wake_match(command_text)

                    if match:

                        command_text = command_text[
                            match.end():
                        ].strip()

                    name = parse_command(
                        command_text
                    )

                    if name is not None:

                        commands.put(command_text)

                        voice_status = (
                            "Heard: " + command_text
                        )

                        armed_until = 0
                        wake_latched = False

                        recognizer.Reset()
                        wake_recognizer.Reset()

                        partial_hits = 0

                    else:

                        voice_status = (
                            "Active | Waiting for request"
                        )

                else:

                    voice_status = (
                        "Standby | Say Photonix"
                    )

                wake_latched = False

    finally:

        close_stream()

        if audio is not None:
            audio.terminate()


# ==========================================
# VIRTUAL SPOTLIGHT
# ==========================================

def spotlight(frame, obj):

    x, y = center(obj["box"])

    current = fresh(obj)

    color = (
        (0, 255, 255)
        if current
        else (0, 165, 255)
    )

    radius = 55

    overlay = frame.copy()

    cv2.circle(
        overlay, (x, y),
        radius, color, -1
    )

    frame[:] = cv2.addWeighted(
        overlay, 0.28,
        frame, 0.72, 0
    )

    cv2.circle(
        frame, (x, y),
        radius, color, 3
    )

    cv2.drawMarker(
        frame, (x, y),
        color,
        cv2.MARKER_CROSS,
        25, 2
    )

    label = (
        "FOUND: "
        if current
        else "LAST SEEN: "
    ) + obj["name"]

    cv2.putText(
        frame,
        label,
        (max(5, x-80), max(25, y-65)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75, color, 2
    )


# ==========================================
# NEW: PHYSICAL LED GUIDANCE
# ==========================================

def led_command(target, pending, roi):

    # No active target: switch everything off.

    if target is None:
        return "0"

    # Search in progress: yellow + blue.

    if pending is not None:
        return "S"

    obj = find_object(target)

    # No object found: red traffic light.

    if obj is None:
        return "N"

    # Calculate the horizontal object position.

    x, _ = center(obj["box"])

    rx, _, rw, _ = roi

    zone = max(
        0,
        min(
            7,
            int((x-rx)*8/max(1, rw))
        )
    )

    if LED_REVERSED:
        zone = 7-zone

    # Visible object:
    # Commands 1-8 activate green LEDs.

    if fresh(obj):
        return str(zone+1)

    # Hidden object:
    # Commands a-h activate purple LEDs.

    return chr(ord("a")+zone)


# ==========================================
# NEW: ARDUINO HARDWARE CONTROLLER
# ==========================================

class LEDHardware:

    def __init__(self):

        self.port = None
        self.last = None

        self.retry_at = 0.0
        self.ready_at = 0.0

        self.status = "Connecting"

        try:

            import serial
            self.serial = serial

        except ImportError:

            self.serial = None

            self.status = (
                "PySerial missing (software still works)"
            )

    def disconnect(self):

        if self.port is not None:

            try:
                self.port.close()
            except Exception:
                pass

        self.port = None
        self.last = None

    def update(self, command):

        if self.serial is None:
            return

        now = time.monotonic()

        # Connect or reconnect to Arduino.

        if self.port is None:

            if now < self.retry_at:
                return

            try:

                self.port = self.serial.Serial(
                    ARDUINO_PORT,
                    ARDUINO_BAUD,
                    timeout=1,
                    write_timeout=0.1
                )

                self.ready_at = now+2.0

                self.last = None

                self.status = "Starting Arduino"

            except (
                OSError,
                self.serial.SerialException
            ) as exc:

                self.status = (
                    f"{ARDUINO_PORT} unavailable (retrying)"
                )

                self.retry_at = now+3.0

                print("Photonix LED:", exc)

                return

        if now < self.ready_at:
            return

        # Avoid sending repeated commands.

        if command == self.last:
            return

        try:

            self.port.write(
                command.encode("ascii")
            )

            self.last = command

            self.status = (
                f"{ARDUINO_PORT} connected | LED: {command}"
            )

            print("Photonix LED:", command)

        except (
            OSError,
            self.serial.SerialException
        ) as exc:

            self.disconnect()

            self.retry_at = now+3.0

            self.status = "Disconnected (retrying)"

            print("Photonix LED:", exc)

    def close(self):

        if self.port is not None:

            try:
                self.port.write(b"0")
            except Exception:
                pass

        self.disconnect()


# ==========================================
# MAIN APPLICATION
# ==========================================

# ==========================================
# PAN-TILT GUIDANCE (prototype, not calibrated)
# ==========================================
PAN_INVERT = False
TILT_INVERT = False
PAN_MIN, PAN_MAX = 0, 180  # Requested pan command range; check physical clearance
TILT_MIN, TILT_MAX = 45, 135
SERVO_INTERVAL = 0.30  # seconds between angle commands
SERVO_DEADBAND = 4     # ignore small angle changes


# ==========================================
# ADDED: CALIBRATED PHYSICAL LIGHT AIMING
# ==========================================
# These are servo command angles, not camera angles.
# On this bracket: smaller tilt = UP, larger tilt = DOWN.
# Keep camera and bracket fixed relative to the desk after calibration.
LIGHT_CAL_FILE = BASE / "photonix_light_calibration_simple.json"
AIM_REQUIRE_CALIBRATION = True
AIM_MAP = None
AIM_STATUS = "Light: press K to calibrate"
LIGHT_CAL_MIN = 6
LIGHT_CAL_MAX = 60


class LightCalibration:
    """Interpolate measured camera pixels -> pan/tilt commands.

    The LED and camera need not share the same optical centre.
    Calibration is valid for a fixed camera, bracket and workspace plane.
    """
    def __init__(self, points, width, height):
        self.width = int(width)
        self.height = int(height)
        self.points = np.asarray(points, dtype=float)
        a = self.points
        if (a.ndim != 2 or a.shape[1] != 4
                or not LIGHT_CAL_MIN <= len(a) <= LIGHT_CAL_MAX
                or not np.isfinite(a).all()):
            raise ValueError("Invalid light calibration points")
        if (np.any(a[:, 0] < 0) or np.any(a[:, 0] >= width)
                or np.any(a[:, 1] < 0) or np.any(a[:, 1] >= height)
                or np.any(a[:, 2] < PAN_MIN) or np.any(a[:, 2] > PAN_MAX)
                or np.any(a[:, 3] < TILT_MIN) or np.any(a[:, 3] > TILT_MAX)):
            raise ValueError("Calibration point or angle outside limits")
        for i in range(len(a)):
            if np.any(np.linalg.norm(a[i+1:, :2] - a[i, :2], axis=1) < 8):
                raise ValueError("Calibration points are too close together")
        hull = cv2.convexHull(a[:, :2].astype(np.float32))
        if cv2.contourArea(hull) < max(1000, 0.005 * width * height):
            raise ValueError("Spread light points over a larger area of the desk")

        # Triangulation provides local interpolation without a global linear
        # assumption or overlapping triangles. No extra Python packages.
        mesh = cv2.Subdiv2D((0, 0, self.width, self.height))
        for x, y in a[:, :2]:
            mesh.insert((float(x), float(y)))
        self.triangles = []
        for raw in mesh.getTriangleList():
            vertices = np.asarray(raw, dtype=float).reshape(3, 2)
            ids = []
            for vertex in vertices:
                distances = np.linalg.norm(a[:, :2] - vertex, axis=1)
                index = int(np.argmin(distances))
                if distances[index] > 0.1:
                    break
                ids.append(index)
            if len(ids) != 3 or len(set(ids)) != 3:
                continue
            tri = a[ids]
            mat = (tri[1:, :2] - tri[0, :2]).T
            if abs(np.linalg.det(mat)) < 1e-6:
                continue
            self.triangles.append((tri[0, :2], np.linalg.inv(mat), tri[:, 2:]))
        if not self.triangles:
            raise ValueError("Light calibration is not two-dimensional")

    def angles(self, x, y):
        q = np.array([x, y], dtype=float)
        if not np.isfinite(q).all():
            return None
        for origin, inverse, values in self.triangles:
            u, v = inverse @ (q - origin)
            weights = np.array([1-u-v, u, v])
            if np.min(weights) >= -1e-7:
                pan, tilt = weights @ values
                return (
                    int(round(np.clip(pan, PAN_MIN, PAN_MAX))),
                    int(round(np.clip(tilt, TILT_MIN, TILT_MAX)))
                )
        # Do not extrapolate or point outside the measured workspace.
        return None


def load_light_calibration(width, height):
    global AIM_MAP, AIM_STATUS
    AIM_MAP = None
    AIM_STATUS = "Light: press K to calibrate"
    try:
        data = json.loads(LIGHT_CAL_FILE.read_text(encoding="utf-8"))
        if data["size"] != [width, height]:
            raise ValueError("Camera resolution changed")
        AIM_MAP = LightCalibration(data["points"], width, height)
        AIM_STATUS = "Light calibrated"
        print("Photonix light calibration loaded:", len(AIM_MAP.points), "points")
    except FileNotFoundError:
        print("Photonix: press K in the normal camera window to calibrate the light.")
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        print("Photonix: light calibration unavailable; press K:", exc)


def light_sweep_positions():
    """Sixteen poses, one axis at a time, without jumping between rows."""
    pans = (60, 80, 100, 120)
    tilts = (90, 105, 120, 135)
    return [(p, t) for i, t in enumerate(tilts)
            for p in (pans if i % 2 == 0 else pans[::-1])]


class LightSweep:
    def __init__(self):
        self.poses = light_sweep_positions()
        self.index = 0
        self.points = []
        self.history = []
        self.angles = self.poses[0]
        self.changed_at = time.monotonic()

    @property
    def finished(self):
        return self.index >= len(self.poses)

    def move(self, angles):
        self.angles = tuple(angles)
        self.changed_at = time.monotonic()

    def advance(self, point=None):
        self.history.append((self.index, self.angles, point is not None))
        if point is not None:
            self.points.append(point)
        if not self.finished:
            self.index += 1
            if not self.finished:
                self.move(self.poses[self.index])
            else:
                self.changed_at = time.monotonic()

    def undo(self):
        if not self.history:
            return False
        self.index, angles, recorded = self.history.pop()
        if recorded:
            self.points.pop()
        self.move(angles)
        return True

    def record(self, x, y):
        if len(self.points) >= LIGHT_CAL_MAX:
            return "Point limit reached; press Enter to save."
        if any(tuple(p[2:]) == self.angles for p in self.points):
            return "Angle already recorded; adjust it or skip."
        if any(np.hypot(x-p[0], y-p[1]) < 8 for p in self.points):
            return "Too close to a previous point; adjust or skip."
        self.advance([x, y, *self.angles])
        return None


def calibrate_light(cap, hardware, width, height):
    """Click-paced sweep using the existing webcam and Arduino connection."""
    global AIM_MAP, AIM_STATUS
    window = "Photonix | Light calibration"
    sweep = LightSweep()
    view_w = min(width, 1000)
    view_h = max(1, round(height * view_w / width))
    hint = "Clear the bracket path. Press SPACE to start."
    started = False
    ready = False
    click = None
    last_requested = None
    sent_pose = None

    def clicked(event, x, y, flags, param):
        nonlocal click
        if (event == cv2.EVENT_LBUTTONDOWN and started and ready
                and click is None and 0 <= x < view_w and 0 <= y < view_h):
            click = (min(width-1, round(x * width / view_w)),
                     min(height-1, round(y * height / view_h)))

    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, clicked)
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                return "Calibration cancelled: camera read failed"
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            if started:
                if last_requested != sweep.angles:
                    # Calibration has its own exact-command path, with no
                    # tracking deadband and no competition with normal aiming.
                    last_requested = sweep.angles
                    sent_pose = None
                    ready = False
                sent_pose = hardware.calibration_pose(sweep.angles, sent_pose)
                ready = (sent_pose is not None
                         and hardware.port is sent_pose[0]
                         and sent_pose[1] == sweep.angles
                         and hardware.last == "S"
                         and time.monotonic() - max(sweep.changed_at,
                                                    sent_pose[2]) >= 1.5)
            else:
                hardware.update("0")
                ready = False

            view = cv2.resize(frame, (view_w, view_h))
            for i, (x, y, pan, tilt) in enumerate(sweep.points):
                loc = (round(x*view_w/width), round(y*view_h/height))
                cv2.circle(view, loc, 6, (0, 255, 0), 2)
                cv2.putText(view, str(i+1), (loc[0]+8, loc[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            view = cv2.copyMakeBorder(view, 0, 144, 0, 0, cv2.BORDER_CONSTANT,
                                      value=(18, 18, 18))
            phase = (f"Recorded points: {len(sweep.points)} (minimum {LIGHT_CAL_MIN})" if sweep.finished else
                     f"Step {sweep.index+1}/{len(sweep.poses)} | Recorded: {len(sweep.points)} (min {LIGHT_CAL_MIN})")
            status = ("Press SPACE to start" if not started else
                      "CLICK the actual light on the desk" if ready else
                      "MOVING / CONNECTING - wait")
            if sweep.finished and ready:
                status = "Adjust and CLICK to add points; ENTER saves all recorded points"
            lines = [
                phase,
                status,
                "CLICK = record point | ENTER = save all | SPACE = skip | ESC = cancel",
                f"Pan {sweep.angles[0]} ({PAN_MIN}-{PAN_MAX}) | Tilt {sweep.angles[1]} | A/D, W/S, Z undo, P resend",
                hint,
            ]
            for i, text in enumerate(lines):
                color = ((80, 255, 130) if ready else (0, 215, 255)) if i == 1 else (255, 255, 255)
                cv2.putText(view, text, (8, view_h+22+26*i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            cv2.imshow(window, view)
            key = cv2.waitKey(30) & 0xFF
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return "Light calibration cancelled; previous settings kept"
            if not started:
                if key == 32:
                    started = True
                    sweep.changed_at = time.monotonic()
                    hint = "Click the centre of the real light patch, not the object."
                continue
            if click is not None:
                x, y = click
                click = None
                if (ready and sent_pose is not None
                        and hardware.port is sent_pose[0]
                        and sent_pose[1] == sweep.angles):
                    error = sweep.record(x, y)
                    hint = error or f"Recorded {len(sweep.points)} points."
                    if not error:
                        print("Photonix light calibration point:", sweep.points[-1])
                        ready = False
                # Do not process another movement or save in the same iteration.
                continue
            if key == 32 and not sweep.finished and ready:
                sweep.advance()
                ready = False
                hint = "Skipped unobservable position."
            elif key in (ord("p"), ord("P")):
                sent_pose = None
                sweep.changed_at = time.monotonic()
                ready = False
                hint = "Resending exact pan and tilt command."
            elif key in (ord("z"), ord("Z")):
                if sweep.undo():
                    ready = False
                    hint = "Last step undone; record again."
            elif key in (ord("a"), ord("A"), ord("d"), ord("D"),
                         ord("w"), ord("W"), ord("s"), ord("S")):
                p, t = sweep.angles
                if key in (ord("a"), ord("A")):
                    p -= 5
                elif key in (ord("d"), ord("D")):
                    p += 5
                elif key in (ord("w"), ord("W")):
                    t -= 5  # UPWARD
                else:
                    t += 5  # DOWNWARD
                new_angles = (max(PAN_MIN, min(PAN_MAX, p)),
                              max(TILT_MIN, min(TILT_MAX, t)))
                if new_angles == sweep.angles:
                    hint = "Angle limit reached; reverse direction or skip."
                else:
                    sweep.move(new_angles)
                    ready = False
                    hint = "Adjusted position; click after the light settles."
            elif key in (10, 13):
                if len(sweep.points) < LIGHT_CAL_MIN:
                    hint = f"{len(sweep.points)}/{LIGHT_CAL_MIN} points. CLICK light; ENTER saves all."
                    continue
                try:
                    new_map = LightCalibration(sweep.points, width, height)
                    temp = LIGHT_CAL_FILE.with_suffix(".tmp")
                    temp.write_text(json.dumps({
                        "size": [width, height], "points": sweep.points
                    }, indent=2), encoding="utf-8")
                    temp.replace(LIGHT_CAL_FILE)
                except (OSError, ValueError, TypeError, cv2.error) as exc:
                    hint = str(exc)
                    continue
                AIM_MAP = new_map
                AIM_STATUS = "Light calibrated"
                print("Photonix light calibration saved:", LIGHT_CAL_FILE)
                return f"Light calibrated: {len(sweep.points)} points. Ask Photonix to find an object."
        return "Light calibration cancelled"
    except (OSError, cv2.error) as exc:
        print("Photonix light calibration error:", exc)
        return "Light calibration error; normal program still running"
    finally:
        # Keep the already-open camera and serial port available to Photonix.
        hardware.update("0")
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass


_AIM_LOCK = {"target": None, "xy": None, "candidate": None,
             "stamp": None, "count": 0}


def reset_aim_lock():
    _AIM_LOCK.update(target=None, xy=None, candidate=None, stamp=None, count=0)


def servo_angles(target, pending, roi):
    global AIM_STATUS
    AIM_STATUS = "Light ready" if AIM_MAP is not None else "Light: press K to calibrate"
    if target is None or pending is not None:
        reset_aim_lock()
        return None
    obj = find_object(target)
    if obj is None:
        reset_aim_lock()
        return None
    if AIM_MAP is None:
        return None
    x, y = center(obj["box"])
    rx, ry, rw, rh = roi
    if not (rx <= x < rx+rw and ry <= y < ry+rh):
        reset_aim_lock()
        return None
    measured = AIM_MAP.angles(x, y)
    if measured is None:
        AIM_STATUS = "Object outside calibrated light area"
        reset_aim_lock()
        return None
    state = _AIM_LOCK
    xy = (x, y)
    stamp = obj["last_seen"]
    if state["target"] != target or state["xy"] is None:
        reset_aim_lock()
        state.update(target=target, xy=xy, stamp=stamp)
    elif stamp != state["stamp"]:
        state["stamp"] = stamp
        if np.hypot(x-state["xy"][0], y-state["xy"][1]) <= 20:
            state.update(candidate=None, count=0)
        else:
            c = state["candidate"]
            if c is not None and np.hypot(x-c[0], y-c[1]) <= 30:
                state["count"] += 1
            else:
                state["count"] = 1
            state["candidate"] = xy
            if state["count"] >= 2 or not fresh(obj):
                state.update(xy=xy, candidate=None, count=0)
    angles = AIM_MAP.angles(*state["xy"])
    AIM_STATUS = f"Light aiming: {angles[0]}/{angles[1]}" if angles else "Light outside calibrated area"
    return angles


class PanTiltHardware(LEDHardware):
    """Use the existing COM port for lights and motors; never open a second one."""
    def __init__(self):
        super().__init__()
        self._servo_port = None
        self._last_angles = None
        self._last_servo_time = float("-inf")
        self._cal_led_time = float("-inf")

    def calibration_pose(self, angles, previous=None):
        """Send one exact absolute pan/tilt command per calibration pose.

        The return value records a serial write, not measured servo motion.
        Separate LED and servo transmissions to give the firmware time to
        process the LED byte before a line-based pan/tilt command arrives.
        """
        before = self.port
        old_led = self.last
        super().update("S")
        now = time.monotonic()
        if self.port is not self._servo_port:
            self._servo_port = self.port
            self._last_angles = None
            self._last_servo_time = float("-inf")
            self._cal_led_time = now
        if self.port is None or now < self.ready_at or self.last != "S":
            return None
        if before is not self.port or old_led != "S":
            self._cal_led_time = now
        if previous is not None and previous[0] is self.port and previous[1] == angles:
            return previous
        if now - getattr(self, "_cal_led_time", now) < 0.15:
            return None
        if now - self._last_servo_time < SERVO_INTERVAL:
            return None
        pan, tilt = map(int, angles)
        if not (PAN_MIN <= pan <= PAN_MAX and TILT_MIN <= tilt <= TILT_MAX):
            return None
        wire = f"P {pan} {tilt}\n".encode("ascii")
        try:
            if self.port.write(wire) != len(wire):
                raise OSError("Incomplete servo command")
            self._last_angles = (pan, tilt)
            self._last_servo_time = time.monotonic()
            self.status = f"{ARDUINO_PORT} | Sent pan {pan}, tilt {tilt}"
            print(f"CALIBRATION TX: P {pan} {tilt}", flush=True)
            return (self.port, (pan, tilt), self._last_servo_time)
        except (OSError, self.serial.SerialException) as exc:
            self.disconnect()
            self.retry_at = now + 3.0
            self.status = "Calibration serial error (retrying)"
            print("Photonix calibration servo:", exc)
            return None

    def update(self, command, angles=None):
        # The parent retains its original LED protocol and reconnect handling.
        previous_port, previous_led = self.port, self.last
        super().update(command)
        if self.port is not self._servo_port:
            self._servo_port = self.port
            self._last_angles = None
            self._last_servo_time = float("-inf")
        now = time.monotonic()
        if self.port is None or now < self.ready_at:
            return
        if previous_port is not self.port or previous_led != self.last:
            self._cal_led_time = now
        if now - self._cal_led_time < 0.15:
            return
        if angles is None:
            # Hold position; don't move for an unknown or cleared target.
            self._last_angles = None
            return
        if now - self._last_servo_time < SERVO_INTERVAL:
            return
        if self._last_angles is not None and max(
            abs(a - b) for a, b in zip(angles, self._last_angles)
        ) < SERVO_DEADBAND:
            return
        pan, tilt = angles
        if not (PAN_MIN <= pan <= PAN_MAX and TILT_MIN <= tilt <= TILT_MAX):
            return
        try:
            self.port.write(f"P {pan} {tilt}\n".encode("ascii"))
            self._last_angles = angles
            self._last_servo_time = now
            print(f"Photonix aim command: {pan} {tilt} | LED: {command}")
        except (OSError, self.serial.SerialException) as exc:
            self.disconnect()
            self.retry_at = now + 3.0
            self.status = "Disconnected (retrying)"
            print("Photonix servo:", exc)


def main():

    global latest_frame
    global memory_epoch
    global next_id

    cap = open_camera()

    cv2.namedWindow(
        WINDOW, cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW, 1200, 750
    )

    ok, frame = cap.read()

    if not ok:

        cap.release()
        raise RuntimeError("Camera read failed")

    height, width = frame.shape[:2]

    roi = (0, 0, width, height)

    load_light_calibration(width, height)

    cv2.imshow(WINDOW, frame)
    cv2.waitKey(1)

    threading.Thread(
        target=ai_worker,
        daemon=True
    ).start()

    threading.Thread(
        target=voice_worker,
        daemon=True
    ).start()

    elapsed = 0
    mode = "Loading"

    target = None
    pending = None

    message = "System starting..."

    typing = False
    typed = ""

    debug = False

    first_result = True

    # NEW: Start Arduino hardware controller.

    hardware = PanTiltHardware()

    def reset_memory():

        global memory_epoch
        global latest_frame
        global next_id

        tracks.clear()
        next_id = 1

        with lock:

            memory_epoch += 1
            latest_frame = None

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            if frame.shape[:2] != (height, width):

                frame = cv2.resize(
                    frame, (width, height)
                )

            now = time.monotonic()

            h, w = frame.shape[:2]

            with lock:

                latest_frame = (
                    frame.copy(),
                    now,
                    memory_epoch,
                    roi
                )

            # Process completed AI scans.

            while not results.empty():

                (
                    detections,
                    stamp,
                    elapsed,
                    mode,
                    epoch,
                    search_id

                ) = results.get_nowait()

                if epoch != memory_epoch:
                    continue

                update_memory(
                    detections, stamp, mode
                )

                if first_result:

                    message = (
                        "Ready. Say Photonix, find my keys."
                    )

                    first_result = False

                if pending is not None:

                    name, requested_id = pending

                    if search_id >= requested_id:

                        obj = find_object(name)

                        if obj and fresh(obj):

                            message = respond(
                                f"Found your {name}."
                            )

                        elif obj:

                            age = int(max(
                                0,
                                now-obj["last_seen"]
                            ))

                            message = respond(
                                f"Your {name} was last seen "
                                f"{age} seconds ago. "
                                "Highlighting its last known location."
                            )

                        else:

                            message = respond(
                                f"I cannot locate your {name}."
                            )

                        pending = None

                elif search_id:

                    message = (
                        "SAHI search complete"
                        if mode == "SAHI"
                        else "SAHI search failed"
                    )

            # Voice and typed requests.

            while not commands.empty():

                text = commands.get_nowait()

                name = parse_command(text)

                if name is None:

                    message = respond(
                        "I did not recognize that object."
                    )

                    continue

                target = name
                reset_aim_lock()

                obj = find_object(name)

                if obj and fresh(obj):

                    pending = None

                    message = respond(
                        f"Found your {name}."
                    )

                elif ai_status.startswith("AI error"):

                    pending = None

                    message = respond(
                        "Recognition engine unavailable."
                    )

                else:

                    requested_id = request_search()

                    pending = (
                        name, requested_id
                    )

                    message = f"Searching for {name}..."

            if (
                pending is not None
                and ai_status.startswith("AI error")
            ):

                pending = None

                message = (
                    "Recognition engine unavailable"
                )

            # Remove expired memories.

            for tid in list(tracks):

                if (
                    now-tracks[tid]["last_seen"]
                    > MEMORY_SECONDS
                ):

                    del tracks[tid]

            display = frame.copy()

            rx, ry, rw, rh = roi

            cv2.rectangle(
                display,
                (rx, ry),
                (rx+rw-1, ry+rh-1),
                (255, 180, 50), 1
            )

            visible_count = 0

            for tid, obj in tracks.items():

                if not visible(obj):
                    continue

                if not obj["confirmed"]:
                    continue

                visible_count += 1

                x1, y1, x2, y2 = obj["box"]

                if obj["source"] == "TM":

                    color = (255, 210, 80)

                elif obj["source"] == "YOLO+TM":

                    color = (80, 255, 160)

                else:

                    color = (60, 230, 60)

                cv2.rectangle(
                    display,
                    (x1, y1), (x2, y2),
                    color, 2
                )

                label = (
                    f"{obj['name']} #{tid} "
                    f"{obj['score']:.0%} "
                    f"[{obj['source']}]"
                )

                cv2.putText(
                    display,
                    label,
                    (x1, max(20, y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, color, 2
                )

                if debug:

                    tm_text = (
                        f"TM: {obj['tm_name']} "
                        f"{obj['tm_score']:.0%} "
                        f"{'AGREE' if obj['agreement'] else 'UNSTABLE'}"
                    )

                    yolo_text = (
                        f"YOLO: {obj['yolo_name']} "
                        f"{obj['yolo_score']:.0%}"
                    )

                    cv2.putText(
                        display,
                        tm_text,
                        (x1, min(h-24, y2+18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.47,
                        (255, 200, 40), 1
                    )

                    cv2.putText(
                        display,
                        yolo_text,
                        (x1, min(h-8, y2+34)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.47,
                        (100, 255, 100), 1
                    )

            # Highlight target on screen.

            if target:

                obj = find_object(target)

                if obj:
                    spotlight(display, obj)

            # ==================================
            # NEW: UPDATE PHYSICAL LED HARDWARE
            # ==================================

            angles = servo_angles(target, pending, roi)
            command = led_command(target, pending, roi)
            # Keep found/last-seen status independent of servo calibration.
            # With the existing Arduino protocol, the aiming LED may also light.
            hardware.update(command, angles)

            # Status panels outside camera image.

            display = cv2.copyMakeBorder(
                display,
                144, 42, 0, 0,
                cv2.BORDER_CONSTANT,
                value=(18, 18, 18)
            )

            memory_count = sum(
                obj["confirmed"]
                for obj in tracks.values()
            )

            heading = (
                f"PHOTONIX V1.2.2 | {mode} "
                f"| AI: {elapsed:.2f}s "
                f"| Visible: {visible_count} "
                f"| Memory: {memory_count}"
            )

            lines = [
                heading,
                ai_status + " | " + voice_status,
                message,
                "Hardware: " + hardware.status
            ]

            lines[-1] += " | " + AIM_STATUS

            for i, line in enumerate(lines):

                cv2.putText(
                    display,
                    line[:130],
                    (12, 25+i*34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255) if i == 0
                    else (255, 255, 255),
                    2 if i == 0 else 1
                )

            controls = (
                "H: Thai | M: Mic | T: Type | S: SAHI | "
                "W: Workspace | D: Debug | "
                "C: Clear | R: Reset | ESC"
            )

            controls += " | K: Light calibration"

            if typing:
                controls = "Command: " + typed + "_"

            cv2.putText(
                display,
                controls,
                (12, display.shape[0]-14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255), 1
            )

            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF

            if cv2.getWindowProperty(
                WINDOW, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

            # Typed commands.

            if typing:

                if key == 13:

                    commands.put(typed)

                    typing = False
                    typed = ""

                elif key == 27:

                    typing = False
                    typed = ""

                elif key == 8:

                    typed = typed[:-1]

                elif 32 <= key <= 126:

                    typed += chr(key)

                continue

            if key == 27:
                break

            # Microphone toggle.

            elif key in (ord("h"), ord("H")):
                if mic_muted.is_set():
                    message = "Microphone muted. Press M first."
                elif thai_request.is_set():
                    message = "Thai request already active"
                else:
                    thai_request.set()
                    message = "Thai requested. Speak when THAI | Speak now appears."

            elif key in (ord("m"), ord("M")):

                if mic_muted.is_set():

                    mic_muted.clear()
                    message = "Microphone enabled"

                else:

                    mic_muted.set()
                    message = "Microphone muted"

            # Type a command.

            elif key in (ord("t"), ord("T")):

                typing = True
                typed = ""

            # SAHI deep search.

            elif key in (ord("s"), ord("S")):

                request_search()
                message = "Running SAHI search..."

            # Diagnostic display.

            elif key in (ord("d"), ord("D")):

                debug = not debug

                message = (
                    "Diagnostics enabled"
                    if debug
                    else "Diagnostics disabled"
                )

            # Select workspace.

            elif key in (ord("w"), ord("W")):

                selection = cv2.selectROI(
                    WINDOW,
                    frame,
                    showCrosshair=True,
                    fromCenter=False
                )

                sx, sy, sw, sh = map(
                    int, selection
                )

                if sw > 30 and sh > 30:

                    roi = (sx, sy, sw, sh)

                    reset_memory()

                    target = None
                    pending = None

                    message = "Workspace calibrated"

            # ADDED: calibrate the physical light without reopening hardware.
            elif key in (ord("k"), ord("K")):
                target = None
                pending = None
                message = calibrate_light(cap, hardware, width, height)

            # Clear spotlight and physical LEDs.

            elif key in (ord("c"), ord("C")):

                target = None
                pending = None

                message = "Target cleared"

            # Reset spatial memory.

            elif key in (ord("r"), ord("R")):

                reset_memory()

                target = None
                pending = None

                message = "Spatial memory reset"

    finally:

        stop.set()

        # Switch off LEDs and close Arduino.

        hardware.close()

        cap.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    main()