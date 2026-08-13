import file_helpers.common.common as common

SOURCE = 'src/file_helpers/test_dir'

def test_is_dir():
  assert common.is_dir(SOURCE, 'file-1') == False
  assert common.is_dir(SOURCE, 'dir-1') == True

def test_is_file():
  assert common.is_file(SOURCE, 'file-1') == True
  assert common.is_file(SOURCE, 'dir-1') == False

def test_get_file_names():
  expected_names = ['file-1', 'file-2', 'file-3', 'file-4']

  assert expected_names[0] in common.get_file_names(SOURCE)
  assert 'dir-1' not in common.get_file_names(SOURCE)

def test_get_folder_names():
  expected_output = ['dir-1', 'dir-2', 'dir-3']

  assert 'file-1' not in common.get_folder_names(SOURCE)
  assert expected_output[0] in common.get_folder_names(SOURCE)

def test_get_files_number():
  # 4 files and 3 directories
  assert common.get_files_number(SOURCE) == 4
  assert common.get_files_number(SOURCE) != 3
