# Traffic Sign Recognition System

## Description

Adaptive traffic sign recognition in a video stream in adverse weather (clear, rain, fog, snow; daytime).
One YOLO26 detector fine-tuned on clean images and images with rain, fog and snow finds the signs; they are tracked with
ByteTrack. The weather recognised by the classifier sets the detection threshold of the tracker and how many detections a
track needs before it is shown (more in rain, fog and snow). The class of a sign is stabilised by voting weighted by the
detector confidence.

## Project Structure
```
|-- docs/thesis-spec.md     design the thesis describes
|-- models/                 model weights of the app and the notebooks (not in git, see models/README.md)
|-- notebooks/              training and experiments (Colab)
|-- src/
|   |-- classifier/         weather classifier and probability smoothing
|   |-- config/             config.yaml with all parameters, settings, logging
|   |-- detector/           all-weather sign detector
|   |-- tracker/            ByteTrack and weighted voting
|   |-- ui/                 PyQt5 app
|   |-- video/              pipeline, drawing, JSON/CSV output
|   |-- main.py             app
|   |-- process_video.py    headless run with speed log
```
## Run

```
cd tsr
python src/main.py
```

The detector of the app is `models/all_weather.mlpackage`, the Core ML export of `models/all_weather.pt`: on a Mac it runs
on the Neural Engine and keeps its speed over long videos (it needs `coremltools`, `pip install coremltools`). On other
systems set `paths.detector` to `models/all_weather.pt`, which runs through PyTorch on the `device` of the config.

The window plays the video at its own speed: frames the pipeline cannot keep up with are skipped (`ui.realtime` in
`src/config/config.yaml`; `false` processes every frame and slows the video down).

Headless, for experiments (every frame is processed):

python src/process_video.py test_videos/clear_maribor_30s.mp4 [--start FRAME] [--max-frames N]

The app is in English or Ukrainian: `ui.language` in `src/config/config.yaml` sets the start language, the EN / УКР switch at the
right of the playback buttons changes it.

Results go to `output/` (`.jsonl` with one frame per line and `.csv` with one row per sign), logs to `logs/tsr.log`.
