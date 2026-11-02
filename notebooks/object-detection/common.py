import matplotlib.patches as patches
import matplotlib.pyplot as plt
import json
import math
import os
import random
import shutil
import cv2
import zlib
import csv

from collections import Counter
from pathlib import Path

# ----------------------- image utils

def read_image(path):
  image = cv2.imread(str(path))
  if image is None:
    raise FileNotFoundError(path)

  return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def image_seed(items):
  return zlib.crc32('/'.join(map(str, items)).encode()) & 0xFFFFFFFF

# ----------------------- plot utils

def show_bar(categories, values, xlabel, ylabel, title):
  plt.figure(figsize=(16, 8))
  plt.bar(categories, values, color='steelblue')

  plt.xticks(rotation=90)
  plt.xlabel(xlabel)
  plt.ylabel(ylabel)
  plt.title(title)
  plt.tight_layout()

  plt.show()

def read_yolo_boxes(label_file, width, height):
  """Boxes of a YOLO label file as (class id, x, y, w, h) in pixels, x and y the top left corner."""
  if not label_file.exists():  # an image without signs has no label file
    return []

  boxes = []
  for line in label_file.read_text().splitlines():
    cls_idx, x_center, y_center, w, h = line.split()
    w, h = float(w) * width, float(h) * height
    boxes.append((int(cls_idx), float(x_center) * width - w / 2, float(y_center) * height - h / 2, w, h))

  return boxes

def show_yolo_samples(dataset_dir, split, names, num=9, cols=3, seed=None):
  """Random images of a YOLO dataset with their boxes and class names, to check the labels."""
  image_dir = Path(dataset_dir) / 'images' / split
  label_dir = Path(dataset_dir) / 'labels' / split
  samples = random.Random(seed).sample(sorted(image_dir.iterdir()), num)
  images = [read_image(path) for path in samples]

  rows = math.ceil(num / cols)
  aspect = images[0].shape[0] / images[0].shape[1]  # panels shaped like the first image, other shapes fit inside them
  _, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows * aspect + 0.4 * rows), squeeze=False)
  for ax, path, image in zip(axes.flat, samples, images):
    height, width = image.shape[:2]
    ax.imshow(image)
    for cls_idx, x, y, w, h in read_yolo_boxes(label_dir / f'{path.stem}.txt', width, height):
      ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.5, edgecolor='lime', facecolor='none'))
      ax.text(x, y - 8, names[cls_idx], color='lime', fontsize=8)
    ax.set_title(path.name)

  for ax in axes.flat:
    ax.axis('off')

  plt.tight_layout()
  plt.show()

def show_yolo_crops(dataset_dir, split, names, num=24, cols=8, context=1.0, min_size=64, seed=None):
  """Random boxes of a YOLO dataset cut out with some context and titled with their class: checks the classes of small signs."""
  image_dir = Path(dataset_dir) / 'images' / split
  label_dir = Path(dataset_dir) / 'labels' / split
  image_paths = {path.stem: path for path in image_dir.iterdir()}
  # (stem, line index) of every box; the boxes are scaled once the image is read
  boxes = [(file.stem, i) for file in sorted(label_dir.glob('*.txt')) for i in range(len(file.read_text().splitlines()))]
  samples = random.Random(seed).sample(boxes, num)

  rows = math.ceil(num / cols)
  _, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.4 * rows), squeeze=False)
  for ax, (stem, i) in zip(axes.flat, samples):
    image = read_image(image_paths[stem])
    height, width = image.shape[:2]
    cls_idx, x, y, w, h = read_yolo_boxes(label_dir / f'{stem}.txt', width, height)[i]
    half = max(max(w, h) * (1 + 2 * context), min_size) / 2  # the box in the middle, context times its size on every side
    cx, cy = x + w / 2, y + h / 2
    left, top = int(max(0, cx - half)), int(max(0, cy - half))
    right, bottom = int(min(width, cx + half)), int(min(height, cy + half))
    ax.imshow(image[top:bottom, left:right])
    ax.add_patch(patches.Rectangle((x - left, y - top), w, h, linewidth=1, edgecolor='lime', facecolor='none'))
    ax.set_title(f'{names[cls_idx]} ({w:.0f}×{h:.0f})', fontsize=9)

  for ax in axes.flat:
    ax.axis('off')

  plt.tight_layout()
  plt.show()

# ----------------------- json utils

def get_labels(path):
  with open(path) as f:
    labels = json.load(f)

  return labels

# ----------------------- csv utils

def write_rows(path, rows, fields):
  with open(path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

# ----------------------- file utils

def is_file(source, name):
  return os.path.isfile(os.path.join(source, name))

def is_dir(source, name):
  return os.path.isdir(os.path.join(source, name))

def get_file_names(source):
  return [name for name in os.listdir(source) if is_file(source, name)]

def get_folder_names(source):
  return [name for name in os.listdir(source) if is_dir(source, name)]

def get_files_number(source):
  return len(get_file_names(source))

def link_or_copy(src, dst):
  try:
    os.link(src, dst)
  except OSError:
    shutil.copy2(src, dst)

def count_classes_in_split(labels_dir):
    counts = Counter()
    for label_file in Path(labels_dir).glob("*.txt"):
        for line in label_file.read_text().splitlines():
            cls_idx = int(line.split()[0])
            counts[cls_idx] += 1

    return counts
