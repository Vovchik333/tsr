import matplotlib.pyplot as plt
import json
import os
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
