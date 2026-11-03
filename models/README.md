# Models

Weights used by the app (`src/config/config.yaml`) and by the notebooks (`notebooks/object-detection/constants.py`).
The weights are not in git (`*.pt`, `*.pth` in `.gitignore`); this file is.

A notebook writes its models to its own `runs/` folder. A model gets here only by a deliberate copy, so a rerun of a
notebook never changes the model of the app or the numbers of the thesis. After a copy, update the table and the checksum.

| File | What | Used by | From | Trained |
|---|---|---|---|---|
| `all_weather.pt` | YOLO26n sign detector, 200 DFG classes, fine-tuned from `best.pt` for 30 epochs on 25 % clean / 25 % rain / 25 % fog / 25 % snow images | app (`paths.detector`) | `7_tsr_model_weather_finetuning.ipynb` (Colab), copy of `notebooks/object-detection/runs/weather_experts/all_weather.pt` | 2026-10-26 |
| `best.pt` | YOLO26n sign detector, 200 DFG classes, 100 epochs on the real DFG train images only (no DFG-aug, no weather), imgsz 1280 | base of the fine-tuning and of the comparisons in the notebooks | Colab run `dfg_yolo26` | 2026-10-04 |
| `best_wrw.pth` | MobileNetV3-Large weather classifier, classes clear / fog / rain / snow (`architecture`, `classes`, `model_state_dict`) | app (`paths.classifier`) | `2_weather_recognition.ipynb` (Colab, `MyDrive/tsr/weather_recognition/best_wrw.pth`) | 2026-10-25 |

Detectors on the DFG test set, mAP50-95 (`notebooks/object-detection/runs/expert_evaluation/summary.csv`):

| Model | clean | fog | snow | rain | mPC |
|---|---|---|---|---|---|
| `best.pt` | 0.670 | 0.621 | 0.268 | 0.396 | 0.428 |
| `all_weather.pt` | 0.685 | 0.657 | 0.424 | 0.487 | 0.523 |

## Checksums

Check a copy with `shasum -a 256 models/*.pt models/*.pth`.

```
5b8773a192624d5d6c8576a3665711bb06a734621ab00f90504cb6b07f9c29a3  all_weather.pt
02ecbb698af95e49c956e0cc7c0b1c85bef7c6bec56fb55a28978c9490348f81  best.pt
7ac3b490338a3914fdd3737cba38d7bb92dd980c9bc4563a66c43ceb682f67b4  best_wrw.pth
```
