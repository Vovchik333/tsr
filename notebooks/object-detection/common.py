import matplotlib.pyplot as plt
import json
import os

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
