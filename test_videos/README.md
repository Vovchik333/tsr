# Test videos

Daytime driving videos for the video check (`notebooks/object-detection/9_app_video_check.ipynb`) and the demo of the
app. The videos are not in git (`*.mp4` in `.gitignore`); this file is.

## Experiment clips

Two clips of 30 s at 25 fps, 1920×1080, 750 frames each, with European signs:

| File | Weather | Scene | Cut from | Start in that file | Original segment |
|---|---|---|---|---|---|
| `clear_maribor_30s.mp4` | clear, sunny | city of Maribor, Slovenia (signs as in DFG) | `clear_maribor.mp4` | 0:40 | 1:40–2:10 |
| `snow_kleinwalsertal_30s.mp4` | snowfall, snow on the road | village in Kleinwalsertal, Austria | `snow_kleinwalsertal.mp4` | 0:15 | 9:45–10:15 |

Each clip is the 30 s of its source with the most signs tracked by the app. Made with the ffmpeg of imageio-ffmpeg:

```bash
FF=$(venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
$FF -ss 40 -i test_videos/clear_maribor.mp4 -t 30 -vf fps=25 -c:v libx264 -crf 18 -preset medium -an test_videos/clear_maribor_30s.mp4
$FF -ss 15 -i test_videos/snow_kleinwalsertal.mp4 -t 30 -vf fps=25 -c:v libx264 -crf 18 -preset medium -an test_videos/snow_kleinwalsertal_30s.mp4
```

## Sources (YouTube, downloaded 2026-11-07)

Segments of public driving videos, video stream only, 1920×1080, H.264. Cite the source when a frame is shown in the
thesis; the files are for research use and are not published.

| File | Weather | Source | Segment | fps |
|---|---|---|---|---|
| `clear_maribor.mp4` | clear, sunny, Maribor | [Relaxing Roads 4K, "MARIBOR Slovenia, City Driving Tour 4K"](https://www.youtube.com/watch?v=RtLG8q5JblM) | 1:00–6:00 | 60 |
| `snow_kleinwalsertal.mp4` | snowfall, Austrian village | [Claudio's Travel Channel, "Driving in the German-Austrian Alps, Heavy Snowfall, Kleinwalsertal to Oberallgäu"](https://www.youtube.com/watch?v=IhOZlJDrpKo) | 9:30–14:30 | 60 |
| `rain_germany_truck.mp4` | rain on the windscreen, Germany, view from a truck cab | ["ASMR POV Truck Driving Through Germany in Heavy Rain, Volvo FH 4K"](https://www.youtube.com/watch?v=KnXP_b5ND9o) | 26:00–32:00 | 25 |

Download again (yt-dlp and imageio-ffmpeg in the venv):

```bash
venv/bin/yt-dlp --ffmpeg-location "$FF" -f "299/137" --download-sections "*9:30-14:30" --force-keyframes-at-cuts \
  -o "test_videos/snow_kleinwalsertal.%(ext)s" "https://www.youtube.com/watch?v=IhOZlJDrpKo"
```

(the same with the id and segment of the other rows).

## Demo videos

`dfg_ljubljana.mp4` (clear, Ljubljana), `fog_day.mp4` (fog), `test.mp4` (clear), `china_signs.mp4` (Chinese signs, for
the TT100K detector).
