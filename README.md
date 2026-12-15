# Photonix
Photonix — Privacy-first ambient spatial intelligence combining hybrid computer vision, occlusion memory, bilingual voice interaction and calibrated physical light guidance for accessible and independent living.


<div align="center">

# PHOTONIX

### Light is the Screen. Independence is the Vision.

**Privacy-first ambient spatial intelligence for a more accessible world.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-00979D?style=for-the-badge&logo=arduino&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)

**Visionaries Pitching Competition 2026**  
Bangkok Bank × MIT Media Lab  
Track: Future of Work

</div>

---

## Where Do Lost Things Go?

For some people, losing an object means losing time.
For others, it can mean losing independence.

Photonix is an ambient spatial intelligence system
designed to help people locate everyday objects
through computer vision, spatial memory, voice
interaction and physical light guidance.

Instead of attaching a tracker to every object,
Photonix teaches the environment to recognize
and remember the objects within it.

Its mission is to make everyday environments more
accessible for older adults, neurodivergent
individuals, people with disabilities and anyone
experiencing everyday cognitive overload.

---

## Meet Photonix

<!-- Insert completed prototype photograph here -->

Photonix combines artificial intelligence with a
physical robotic guidance mechanism, transforming
object recognition into real-world assistance.

No individual tracking tags. No mandatory mobile
application. No continuous video archive.

---

## Key Features

| Feature | Description |
|---|---|
| Hybrid Computer Vision | Combines YOLOE with a custom-trained Teachable Machine classifier. |
| Spatial Memory | Remembers last-known object locations for up to 600 seconds. |
| Occlusion Memory | Recalls previously observed locations when objects become hidden. |
| Selective Deep Search | Uses SAHI for more detailed object searches when required. |
| Bilingual Interaction | Supports English and Thai voice commands. |
| Physical Light Guidance | Directs a motorized light mechanism towards the target location. |
| Visual Status Communication | Uses RGB illumination and traffic-light indicators. |
| Local Processing | Core recognition and retrieval operate without cloud inference. |
| Tag-Free Recognition | Recognizes multiple supported objects within a monitored workspace. |

---

## Two Minds, One Vision

Photonix uses a hybrid recognition architecture
that combines general-purpose object detection
with specialized classification.

### YOLOE

Provides general visual recognition and object
localization using a configured object vocabulary.

### Teachable Machine

A custom-trained classifier provides additional
recognition support for everyday objects.

### SAHI

Slicing Aided Hyper Inference divides images into
smaller overlapping regions during requested
deep searches, helping investigate difficult
or smaller targets.

### Recognition and Tracking

- Confidence-based prediction filtering
- Intersection over Union (IoU)
- Centroid-based spatial tracking
- Temporal label voting
- Classification confidence and agreement
- Last-known location retention

<!-- Insert annotated object recognition image -->

---

---

## Supported Objects

The current prototype has a configured vocabulary
of 24 everyday object categories:

| | | |
|---|---|---|
| Keys | Glasses | Scissors |
| Hair clips | Lipstick | Headphones |
| Remote | Notebook | Phone |
| Keyboard | Purse | Bottle |
| Pen | Mouse | Laptop |
| Calculator | Cup | Charger |
| Watch | Spoon | Ruler |
| USB cable | Stapler | Eraser |

Recognition performance varies with lighting,
visibility, object appearance and camera position.
Not every category has been independently validated.

---

## The Science of the Unseen

Photonix maintains temporary spatial records
containing object identities, coordinates,
confidence values and last-seen timestamps.

When an object becomes occluded, the system
can retrieve its last observed location.

This is spatial recall, not literal X-ray vision.

The system cannot determine whether a completely
hidden object has moved without observing it again.

<!-- Insert before-and-after occlusion photographs -->

---

## When Light Becomes Language

Photonix converts digital recognition into
physical guidance using calibrated servo angles
and visual status indicators.

### NeoPixel Status Indicators

| Colour | Meaning |
|---|---|
| Blue | Searching for an object |
| Green | Object currently detected |
| Purple | Last-known location retrieved |
| Off | No successful target indication |

### Traffic Light Indicators

| Colour | Meaning |
|---|---|
| Yellow | Searching or remembered location |
| Green | Object currently found |
| Red | Object not found |

The prototype uses a 21-point manual calibration
process to map camera-space coordinates to
physical pan-and-tilt angles.

<!-- Insert annotated hardware photograph -->

---

## Hardware Components

| Component | Purpose |
|---|---|
| Arduino UNO R4 Minima | Hardware control |
| Logitech webcam | Visual input |
| Two SG90 servo motors | Pan and tilt movement |
| Pan-tilt bracket | Motorized positioning |
| 8-pixel NeoPixel stick | Coloured light guidance |
| Traffic-light module | Search status communication |
| External 5V power supply | Servo and LED power |
| Laptop | Local AI inference and system control |
| Prototype enclosure | Physical mounting and integration |

### Arduino Pin Configuration

| Component | Pin |
|---|---|
| Red traffic light | D2 |
| Yellow traffic light | D3 |
| Green traffic light | D4 |
| NeoPixel data | D6 |
| Pan servo | D9 |
| Tilt servo | D10 |

<!-- Insert annotated circuit photograph -->

---

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core application development |
| YOLOE-26s-seg | Visual object recognition |
| Teachable Machine | Specialized classification |
| TensorFlow Lite | Lightweight classifier inference |
| SAHI | Selective sliced object detection |
| OpenCV | Camera and image processing |
| PyTorch | Neural network inference |
| NumPy | Numerical and spatial calculations |
| Vosk | Offline English speech recognition |
| Typhoon ASR | Thai speech recognition |
| Sherpa-ONNX | Local Thai speech inference |
| PyAudio | Microphone audio capture |
| PySerial | Arduino communication |
| Arduino C++ | Embedded hardware control |
| Adafruit NeoPixel | RGB LED control |

---

## Research and Development

Photonix evolved through experimentation with
multiple artificial intelligence architectures,
including:

- Gemini-based visual recognition
- RF-DETR
- YOLO-World
- YOLO26 variants
- YOLOE
- SAHI-assisted detection
- Custom Teachable Machine classification

The final prototype adopts a hybrid architecture
that combines general visual recognition,
specialized classification, local inference
and physical hardware integration.

---

## Your Home Is Not Our Dataset

Privacy is a fundamental design principle
of Photonix.

- Core AI inference takes place locally.
- Continuous video footage is not archived.
- Spatial memory retains temporary object metadata.
- Object records expire after 600 seconds.
- The user can manually clear spatial memory.
- Internet-dependent inference is not required
  for the core retrieval pipeline once the
  necessary models are installed.

Future personalized recognition packs would
use consent-based photographs of individual
objects rather than recordings of customers' homes.

---

## The Weight of a Memory

### Implemented Prototype Optimizations

- Latest-frame processing prevents unnecessary
  camera-frame accumulation.
- Region of Interest restricts processing to
  the selected workspace.
- Detector input size of 640.
- Classifier crops of 224 × 224 pixels.
- Up to 35 detection candidates per scan are
  selected for further classification.
- Selective SAHI limits intensive deep searches.
- PyTorch uses a maximum of four CPU threads.
- Expired spatial records are automatically removed.

### Future Memory Optimization

Commercial versions aim to extend spatial memory
from 10 minutes to 24–48 hours through:

- Compact metadata retention
- Encrypted local databases
- Updating existing records instead of duplicating them
- Configurable retention periods
- INT8 model quantization
- Adaptive inference
- Dedicated edge-AI acceleration

Total application RAM consumption and performance
improvements remain subject to benchmarking.

---

## Repository Structure

```text
Photonix/
├── photonix_pan_tilt.py
├── thai_commands.py
├── typhoon_decode.py
├── requirements.txt
├── requirements-thai.txt
├── models/
├── hardware/
├── tests/
├── assets/
├── .gitignore
└── README.md
```

The main entry point is `photonix_pan_tilt.py`.

---

## Installation

### Prerequisites

- Compatible Python installation
- Webcam and microphone
- Arduino IDE
- Arduino UNO R4 Minima
- Required AI model files

### Main Python Environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Thai Recognition Environment

```powershell
python -m venv .venv-typhoon
.\.venv-typhoon\Scripts\python.exe -m pip install -r requirements-thai.txt
```

### AI Model Setup

The following model files must be installed
in their expected locations:

- YOLOE-26s-seg
- MobileCLIP
- Teachable Machine classifier
- Vosk English speech recognition
- Typhoon Thai speech recognition

Detailed model download instructions will be
provided in the models documentation.

### Hardware Setup

1. Assemble the electronic components.
2. Upload the Arduino firmware.
3. Connect the Arduino via USB.
4. Configure the correct serial port.
5. Connect the external servo and LED power supply.
6. Calibrate the physical workspace.

### Run Photonix

```powershell
.\.venv\Scripts\python.exe photonix_pan_tilt.py
```

---

## The Economics of Independence

Photonix is envisioned as a hybrid hardware
and software platform.

| Product | Intended Market |
|---|---|
| Photonix Home | Households and independent living |
| Photonix Work | Offices, laboratories and universities |
| Photonix Care | Accessibility and assisted living |
| Photonix Engine | Spatial intelligence technology licensing |

Potential revenue streams include hardware sales,
personalized recognition packs, institutional
support and software licensing.

---

## Innovation with a Purpose

Photonix aims to contribute to the following
United Nations Sustainable Development Goals:

- **SDG 3:** Good Health and Well-being
- **SDG 4:** Quality Education
- **SDG 8:** Decent Work and Economic Growth
- **SDG 9:** Industry, Innovation and Infrastructure
- **SDG 10:** Reduced Inequalities

These represent intended contributions rather
than independently validated social outcomes.

---

## Current Limitations

The existing system is a functional proof of
concept developed within a limited timeframe.

- Spatial memory currently expires after 600 seconds.
- Servo movement is restricted to 45–135 degrees.
- Guidance uses diffuse LEDs rather than focused optics.
- Recognition is limited by visibility and lighting.
- The workspace requires manual calibration.
- Identical-object tracking requires further development.
- Full RAM, latency and accuracy benchmarking is pending.
- Multilingual recognition requires broader validation.

---

## Beyond the Walls of Today

Future research directions include:

- Extended spatial memory
- Embedded edge-AI processors
- Multi-camera environmental coverage
- Depth sensing and 3D spatial mapping
- Predictive object assistance
- Spatial digital twins
- Augmented reality integration
- Human-robot collaboration
- Collaborative spatial intelligence
- Personalized object recognition packs

Potential applications extend into healthcare,
education, agriculture, industry and accessible
living environments.

---

## Behind the Photons

*Designed. Coded. Trained. Calibrated. Built.*

<!-- Insert prototype development photo gallery -->

<!-- Insert demonstration video link -->

From the first line of code to the first
beam of light.

---

## Acknowledgements

Photonix builds upon technologies and research
from the computer vision, machine learning
and open-source communities.

- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [SAHI](https://github.com/obss/sahi)
- [Teachable Machine](https://teachablemachine.withgoogle.com/)
- [OpenCV](https://opencv.org/)
- [Vosk](https://alphacephei.com/vosk/)
- [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx)
- [Typhoon](https://opentyphoon.ai/)
- [Arduino](https://www.arduino.cc/)
- [United Nations SDGs](https://sdgs.un.org/goals)

---

## Author

**Auhona Chakraborty & Damir Akimov**

Creator and Developer of Photonix

Developed for the Visionaries Pitching Competition
2026 by Bangkok Bank and MIT Media Lab.

---

## Licensing

Project licensing is currently under review.

Third-party libraries, pretrained models and
associated assets remain subject to their
respective licenses.

---

<div align="center">

## PHOTONIX

Because nobody should lose their independence
over something as simple as losing an object.

**Light is the Screen. Independence is the Vision.**

<img width="1200" height="1600" alt="WhatsApp Image 2026-12-13 at 12 12 16" src="https://github.com/user-attachments/assets/045e6027-440c-46f7-ad74-300ec9871f3e" />
<img width="1600" height="876" alt="WhatsApp Image 2026-12-13 at 12 12 21" src="https://github.com/user-attachments/assets/b3d87f31-0df4-4960-b4b4-a4633be24b52" />
<img width="703" height="382" alt="Photonix" src="https://github.com/user-attachments/assets/c633cc2b-39f8-4891-8b8d-8a53f1856236" />
<img width="703" height="373" alt="Photonix (1)" src="https://github.com/user-attachments/assets/647309b0-f534-45b1-b0da-fa8a911604c5" />


</div>
