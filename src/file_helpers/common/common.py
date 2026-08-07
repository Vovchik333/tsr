import os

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

def show_files_num_in_folders(dir):
  folder_names = get_folder_names(dir)

  for name in folder_names:
    files_num = get_files_number(f'{dir}/{name}')
    print(f'Folder {name:10s} -> {files_num:6d} files')
