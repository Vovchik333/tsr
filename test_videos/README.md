# Test videos

Daytime driving videos for the video check (`notebooks/object-detection/9_app_video_check.ipynb`) and the demo of the
app. The videos are not in git (`*.mp4` in `.gitignore`); this file is.

## Experiment clips

Two clips of 30 s at 25 fps, 750 frames each, with European signs: `clear_maribor_30s.mp4` 1920×1080,
`snow_kleinwalsertal_30s.mp4` 1920×904 (the source has black letterbox bars above and below the picture; the clip is
cut without them, as a car camera sees the road):

| File | Weather | Scene | Cut from | Start in that file | Original segment |
|---|---|---|---|---|---|
| `clear_maribor_30s.mp4` | clear, sunny | city of Maribor, Slovenia (signs as in DFG) | `clear_maribor.mp4` | 1:14 | 2:14–2:44 |
| `snow_kleinwalsertal_30s.mp4` | snowfall, snow on the road | village in Kleinwalsertal, Austria | `snow_kleinwalsertal.mp4` | 0:35 | 10:05–10:35 |

Each clip is the 30 s of the whole original video (31:27 and 44:35, screened at one frame per second) with the most
detector boxes of signs (confidence ≥ 0.4, side ≥ 30 px at 1080p) among the windows the weather classifier sees as
the weather of the clip (clear, or rain / fog / snow) in at least 90 % of the seconds. Made with the ffmpeg of
imageio-ffmpeg:

```bash
FF=$(venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
$FF -ss 74 -i test_videos/clear_maribor.mp4 -t 30 -vf fps=25 -c:v libx264 -crf 18 -preset medium -an test_videos/clear_maribor_30s.mp4
$FF -ss 35 -i test_videos/snow_kleinwalsertal.mp4 -t 30 -vf "crop=1920:904:0:88,fps=25" -c:v libx264 -crf 18 -preset medium -an test_videos/snow_kleinwalsertal_30s.mp4
```

## Sources (YouTube, downloaded 2026-11-07)

Segments of public driving videos, video stream only, 1920×1080, H.264. Cite the source when a frame is shown in the
thesis; the files are for research use and are not published.

| File | Weather | Source | Segment | fps |
|---|---|---|---|---|
| `clear_maribor.mp4` | clear, sunny, Maribor | [Relaxing Roads 4K, "MARIBOR Slovenia, City Driving Tour 4K"](https://www.youtube.com/watch?v=RtLG8q5JblM) | 1:00–6:00 | 60 |
| `snow_kleinwalsertal.mp4` | snowfall, Austrian village | [Claudio's Travel Channel, "Driving in the German-Austrian Alps, Heavy Snowfall, Kleinwalsertal to Oberallgäu"](https://www.youtube.com/watch?v=IhOZlJDrpKo) | 9:30–14:30 | 60 |

Download again (yt-dlp and imageio-ffmpeg in the venv):

```bash
venv/bin/yt-dlp --ffmpeg-location "$FF" -f "299/137" --download-sections "*9:30-14:30" --force-keyframes-at-cuts \
  -o "test_videos/snow_kleinwalsertal.%(ext)s" "https://www.youtube.com/watch?v=IhOZlJDrpKo"
```

(the same with the id and segment of the other row).
