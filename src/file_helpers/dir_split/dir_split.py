import os
import shutil
from file_helpers.common.common import get_files_number, get_folder_names, get_file_names

def create_train_test_dirs(destination, dir_name):
  train_dir = f'{destination}/train/{dir_name}'
  val_dir = f'{destination}/val/{dir_name}'

  os.makedirs(train_dir, exist_ok=True)
  os.makedirs(val_dir, exist_ok=True)

  return train_dir, val_dir

def train_test_split_folders(source, destination, dir_name, train_size=0.6):
  train_dir, val_dir = create_train_test_dirs(destination, dir_name)

  files = get_file_names(source)
  files_num = get_files_number(source)

  train_end = round(files_num * train_size)

  for i, file_name in enumerate(files):
    full_file_name = os.path.join(source, file_name)

    if i < train_end:
      shutil.copy(full_file_name, train_dir)
    else:
      shutil.copy(full_file_name, val_dir)

def create_train_test_splits(source, destination, train_size=0.9):
  folder_names = get_folder_names(source)

  if os.path.exists(destination):
    shutil.rmtree(destination)

  for name in folder_names:
    train_test_split_folders(f'{source}/{name}', destination, name, train_size)
