import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import json
import math
import os
import random
import shutil
import cv2
import zipfile
import zlib
import csv

from collections import Counter
from pathlib import Path

from PIL import Image

# ----------------------- image utils

def read_image(path):
  image = cv2.imread(str(path))
  if image is None:
    raise FileNotFoundError(path)

  return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def write_image(path, image, quality):
  """Write an RGB image (as returned by read_image) as JPEG with the given quality."""
  if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]):
    raise OSError(f'Cannot write {path}')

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

def markdown_table(columns, rows, align=None):
  """Markdown table of formatted cells for IPython.display.Markdown; align is l or r per column (default: l, then r)."""
  align = align or 'l' + 'r' * (len(columns) - 1)
  marks = {'l': '---', 'r': '---:'}
  lines = ['| ' + ' | '.join(columns) + ' |', '|' + '|'.join(marks[a] for a in align) + '|']
  lines += ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows]

  return '\n'.join(lines)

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

def show_box_crops(boxes, names, cols=8, context=1.0, min_size=64):
  """Boxes (image path, class id, x, y, w, h in pixels) cut out with some context and titled with their class."""
  rows = math.ceil(len(boxes) / cols)
  _, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.4 * rows), squeeze=False)
  for ax, (path, cls_idx, x, y, w, h) in zip(axes.flat, boxes):
    image = read_image(path)
    height, width = image.shape[:2]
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

def show_yolo_crops(dataset_dir, split, names, num=24, seed=None, **kwargs):
  """Random boxes of a YOLO split cut out with some context and titled with their class: checks the classes of small signs."""
  image_paths = {path.stem: path for path in (Path(dataset_dir) / 'images' / split).iterdir()}
  label_files = sorted((Path(dataset_dir) / 'labels' / split).glob('*.txt'))
  # (label file, line index) of every box, scaled to pixels only for the sampled ones
  lines = [(file, i) for file in label_files for i in range(len(file.read_text().splitlines()))]

  boxes = []
  for file, i in random.Random(seed).sample(lines, num):
    with Image.open(image_paths[file.stem]) as image:
      width, height = image.size
    boxes.append((image_paths[file.stem], *read_yolo_boxes(file, width, height)[i]))

  show_box_crops(boxes, names, **kwargs)

# ----------------------- box size utils

def yolo_box_sides(dataset_dir, split):
  """Side √(w·h) of every box of a YOLO split in pixels of its image, and the longest side of that image."""
  image_paths = {path.stem: path for path in (Path(dataset_dir) / 'images' / split).iterdir()}
  sides, longest = [], []
  for label_file in sorted((Path(dataset_dir) / 'labels' / split).glob('*.txt')):
    with Image.open(image_paths[label_file.stem]) as image:
      width, height = image.size
    for _, _, _, w, h in read_yolo_boxes(label_file, width, height):
      sides.append(math.sqrt(w * h))
      longest.append(max(width, height))

  return np.array(sides), np.array(longest)

def box_size_tables(groups, inputs, input_sizes=(1280, 640), stride=8):
  """Markdown tables of box sizes. groups and inputs map a name to (sides, longest) as yolo_box_sides returns them:
  groups get the COCO size groups in pixels of the original image, inputs the sizes at every detector input
  (Ultralytics scales the longest side of an image to imgsz). stride is the one of the finest feature map (P3)."""
  rows = []
  for name, (sides, _) in groups.items():
    rows.append((name, len(sides), f'{np.median(sides):.0f}', f'{(sides < 32).mean():.1%}',
                 f'{((sides >= 32) & (sides < 96)).mean():.1%}', f'{(sides >= 96).mean():.1%}'))
  coco = markdown_table(['boxes', 'signs', 'median side, px', 'small (< 32²)', 'medium (32²–96²)', 'large (≥ 96²)'], rows)

  rows = []
  for name, (sides, longest) in inputs.items():
    for imgsz in input_sizes:
      scaled = sides * imgsz / longest
      rows.append((name, imgsz, f'{np.median(scaled):.1f}', f'{(scaled < stride).mean():.1%}', f'{(scaled < 16).mean():.1%}',
                   f'{(scaled < 32).mean():.1%}'))
  at_input = markdown_table(['boxes', 'detector input', 'median side, px', f'< {stride} px (one P3 cell)', '< 16 px', '< 32 px'],
                            rows)

  return f'Size in pixels of the original image:\n\n{coco}\n\nSize at the detector input:\n\n{at_input}'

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

def zip_dataset(dataset_dir, archive_dir, progress=None):
  """Pack a YOLO dataset into archive_dir/<name>.zip for Colab: one big file reads from Drive much faster than
  thousands of small ones. Paths are relative to the dataset folder; JPEGs are stored, they do not compress."""
  dataset_dir, archive_dir = Path(dataset_dir), Path(archive_dir)
  archive_dir.mkdir(parents=True, exist_ok=True)
  archive = archive_dir / f'{dataset_dir.name}.zip'
  partial = archive_dir / f'{dataset_dir.name}.partial.zip'  # an interrupted run never leaves a broken archive.zip

  files = sorted(path for path in dataset_dir.rglob('*') if path.is_file() and path.suffix != '.cache')
  with zipfile.ZipFile(partial, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
    for path in (progress(files, desc=f'Zipping {dataset_dir.name}') if progress else files):
      z.write(path, path.relative_to(dataset_dir))
  partial.replace(archive)

  print(f'{archive}: {len(files)} files, {archive.stat().st_size / 2**30:.2f} GB')
  return archive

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
