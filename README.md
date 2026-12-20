# Real-Time Indian Traffic Vehicle Detection & Counting System

A computer vision pipeline built with **YOLOv8** and **OpenCV** that detects, tracks, and counts vehicles in Indian road dashcam footage while exporting an annotated output video with a live count overlay.

<img width="1919" height="930" alt="demo" src="https://github.com/user-attachments/assets/8c8f6a92-1cdb-4695-88d3-b2d8c9be53f2" />


## Features
- **Multi-class vehicle detection:** Filters YOLOv8 COCO predictions to `car`, `motorcycle`, `bus`, and `truck` (`classes=[2, 3, 5, 7]`).
- **Persistent ID tracking:** Uses `model.track(..., persist=True)` to follow vehicles across frames and prevent double-counting.
- **Flicker filtering:** Requires each tracked ID to remain visible for at least `MIN_FRAMES` (`5`) before incrementing the count.
- **Live scoreboard & summary:** Draws bounding boxes, track IDs, confidence scores, and cumulative class totals directly onto each frame, and prints final totals after processing.
- **Video export:** Saves the annotated frames to `output.mp4`.

## Why ID-Based Counting?
A fixed horizontal line-crossing trigger works well for overhead CCTV footage, but on a moving dashcam, vehicles ahead travel at similar speeds and oncoming traffic exits off the sides of the frame before reaching a bottom counting line. Tracking unique IDs with a short frame-persistence threshold handles dashcam perspective reliably.

## Tech Stack
- **Python**
- **YOLOv8 (Ultralytics)**
- **OpenCV (`opencv-python`)**

## Repository Structure
```text
indian-traffic-vehicle-counter/
├── vehicle_counter.py
├── requirements.txt
├── demo.png
└── README.md
```

## How to Run

### Option A: Local Setup
1. Clone this repository and move into the folder:
   ```bash
   git clone [https://github.com/SajithhM/indian-traffic-vehicle-counter.git](https://github.com/SajithhM/indian-traffic-vehicle-counter.git)
   cd indian-traffic-vehicle-counter
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place your input video in the project folder and name it `traffic.mp4` (or update `INPUT_VIDEO` in `vehicle_counter.py`).
4. Run the script:
   ```bash
   python vehicle_counter.py
   ```
5. Open the generated `output.mp4` to view the annotated output.

### Option B: Google Colab
1. Open a new notebook in Google Colab and install packages:
   ```bash
   !pip install ultralytics opencv-python -q
   ```
2. Upload `traffic.mp4` using the left sidebar file explorer.
3. Paste and run the contents of `vehicle_counter.py`, then download `output.mp4`.

## Observed Limitations
- **Occlusion in dense lanes:** Large vehicles (such as trucks) can visually overlap smaller adjacent cars, causing the smaller vehicle to be missed or swallowed by the larger bounding box.
- **India-specific classes:** The pre-trained COCO model (`yolov8n.pt`) does not include native classes for common Indian vehicles like auto-rickshaws or tempos.

## Planned Improvements
- Fine-tune YOLOv8 on custom-annotated Indian traffic datasets (prepared with Label Studio) to cover auto-rickshaws, riders, and dense occlusion cases.
- Add an optional line-crossing mode for static overhead CCTV feeds.
- Log timestamped vehicle counts to SQLite for traffic analytics.

## Author
**Sajith M** — B.Tech CSE (AI-ML), SRM Easwari Engineering College, Chennai
