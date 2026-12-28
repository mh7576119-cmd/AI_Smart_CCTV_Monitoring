# AI Smart CCTV Monitoring

Windows desktop CCTV monitoring starter built with Python, PySide6, OpenCV and optional Ultralytics YOLO.

## Features
- Live webcam/camera preview (camera index selection)
- YOLO person and vehicle detection (person, car, motorcycle, bus, truck)
- Configurable rectangular restricted zone and intrusion alert
- Event snapshot and CSV event log
- Automatic short MP4 recording while supported detections continue
- Local configuration and evidence folders

## Install
Python 3.10+ recommended.

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python main.py
```

YOLO model note: On first AI use, Ultralytics may download `yolov8n.pt`; for fully offline deployment, place the model file in the project folder and set `model` in `config.json` to its local path. Camera preview works without YOLO, but AI detections require it.

## Build EXE
```bash
pip install pyinstaller
pyinstaller --noconfirm --windowed --onefile --name AI_Smart_CCTV_Monitoring main.py
```
For a reliable packaged AI build, use a PyInstaller spec that bundles the YOLO model and required runtime files; the one-file command may need adjustment depending on the installed Torch/Ultralytics versions.

## Data folders
`%USERPROFILE%\\AI_Smart_CCTV_Monitoring\\events`
`%USERPROFILE%\\AI_Smart_CCTV_Monitoring\\recordings`

## Important limitations
- This initial version uses one local camera at a time.
- Restricted area is a configurable rectangular zone in normalized frame coordinates.
- It alerts when a detected object's bounding-box centre enters the zone. This is not a certified security system; test camera placement, lighting and false alarms.
- Recording is event-triggered while supported objects are detected; the configured clip window is extended while detections continue.
