# Models

Weights used by the app (`src/config/config.yaml`) and by the notebooks (`notebooks/object-detection/constants.py`).
The weights are not in git (`*.pt`, `*.pth` in `.gitignore`); this file is.

A notebook writes its models to its own `runs/` folder. A model gets here only by a deliberate copy, so a rerun of a
notebook never changes the model of the app or the numbers of the thesis. After a copy, update the table and the checksum.

| File | What | Used by | From | Trained |
|---|---|---|---|---|
| `all_weather.pt` | YOLO26n sign detector, 200 DFG classes, fine-tuned from `best.pt` for 30 epochs on 25 % clean / 25 % rain / 25 % fog / 25 % snow images (Albumentations weather), carries `base_sha256` of `best.pt` | app (`paths.detector`) | `7_tsr_model_weather_finetuning.ipynb` (Colab), copy of `notebooks/object-detection/runs/weather_experts/all_weather.pt` | 2026-11-07 |
| `best.pt` | YOLO26n sign detector, 200 DFG classes, COCO → TT100K → DFG: the TT100K detector fine-tuned (all layers) for 100 epochs on the real DFG train images only (no DFG-aug, no weather), imgsz 1280, AdamW lr0 4.9e-5, batch 8 | base of the fine-tuning and of the comparisons in the notebooks | Colab run `dfg_ts_ft_yolo26` (`4_tsr_model_training_dfg.ipynb`) | 2026-10-06 |
| `best_wrw.pth` | MobileNetV3-Large weather classifier, classes clear / fog / rain / snow (`architecture`, `classes`, `model_state_dict`) | app (`paths.classifier`) | `2_weather_recognition.ipynb` (Colab, `MyDrive/tsr/weather_recognition/best_wrw.pth`) | 2026-10-25 |

Detectors on the DFG test set, mAP50-95 with the one-to-many head and NMS (`end2end: false`, the head of the app);
weather columns are the mean over severities 1–5 (`notebooks/object-detection/runs/expert_evaluation/summary.csv`,
2026-11-07):

| Model | clean | fog | snow | rain | mPC |
|---|---|---|---|---|---|
| `best.pt` | 0.796 | 0.754 | 0.338 | 0.518 | 0.537 |
| `all_weather.pt` | 0.801 | 0.777 | 0.492 | 0.594 | 0.621 |

## Checksums

Check a copy with `shasum -a 256 models/*.pt models/*.pth`.

```
00d3ba8e16a5bce43624c76c0919d5655fb287ce2dfa0fce294e73dc94e63010  models/all_weather.pt
a865965739f074c8ed12d8a3fbbe7c7242ad134506a850e8f6657c91f9163563  models/best.pt
7ac3b490338a3914fdd3737cba38d7bb92dd980c9bc4563a66c43ceb682f67b4  models/best_wrw.pth
```
