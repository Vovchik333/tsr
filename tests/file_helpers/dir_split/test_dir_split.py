import os
from file_helpers.dir_split.dir_split import create_train_test_dirs, train_test_split_folders

def test_creates_train_and_val_dirs(tmp_path):
  destination = str(tmp_path)
  dir_name = "cats"

  train_dir, val_dir = create_train_test_dirs(destination, dir_name)

  assert os.path.isdir(train_dir)
  assert os.path.isdir(val_dir)
  assert train_dir == f"{destination}/train/{dir_name}"
  assert val_dir == f"{destination}/val/{dir_name}"

def test_is_idempotent_when_dirs_already_exist(tmp_path):
  destination = str(tmp_path)
  dir_name = "dogs"

  create_train_test_dirs(destination, dir_name)
  train_dir, val_dir = create_train_test_dirs(destination, dir_name)

  assert os.path.isdir(train_dir)
  assert os.path.isdir(val_dir)

def test_creates_parent_dirs_if_missing(tmp_path):
  destination = str(tmp_path / "nested" / "path")
  dir_name = "birds"

  train_dir, val_dir = create_train_test_dirs(destination, dir_name)

  assert os.path.isdir(train_dir)
  assert os.path.isdir(val_dir)

def _make_source_files(source_dir, count):
  """Helper: create `count` dummy files in source_dir."""
  for i in range(count):
      with open(os.path.join(source_dir, f"file_{i}.txt"), "w") as f:
          f.write("dummy content")

def test_splits_files_by_default_ratio(tmp_path):
  source = tmp_path / "source"
  destination = tmp_path / "destination"
  source.mkdir()

  _make_source_files(source, 10)

  train_test_split_folders(str(source), str(destination), "cats", train_size=0.6)

  train_dir = destination / "train" / "cats"
  val_dir = destination / "val" / "cats"

  train_files = list(train_dir.iterdir())
  val_files = list(val_dir.iterdir())

  assert len(train_files) == 6
  assert len(val_files) == 4

def test_splits_files_with_custom_ratio(tmp_path):
  source = tmp_path / "source"
  destination = tmp_path / "destination"
  source.mkdir()

  _make_source_files(source, 20)

  train_test_split_folders(str(source), str(destination), "dogs", train_size=0.75)

  train_dir = destination / "train" / "dogs"
  val_dir = destination / "val" / "dogs"

  assert len(list(train_dir.iterdir())) == 15
  assert len(list(val_dir.iterdir())) == 5

def test_all_source_files_are_preserved(tmp_path):
  source = tmp_path / "source"
  destination = tmp_path / "destination"
  source.mkdir()

  _make_source_files(source, 7)

  train_test_split_folders(str(source), str(destination), "birds", train_size=0.5)

  train_dir = destination / "train" / "birds"
  val_dir = destination / "val" / "birds"

  copied_names = {f.name for f in train_dir.iterdir()} | {f.name for f in val_dir.iterdir()}
  original_names = {f.name for f in source.iterdir()}

  assert copied_names == original_names

def test_handles_empty_source_dir(tmp_path):
  source = tmp_path / "source"
  destination = tmp_path / "destination"
  source.mkdir()

  train_test_split_folders(str(source), str(destination), "empty_case")

  train_dir = destination / "train" / "empty_case"
  val_dir = destination / "val" / "empty_case"

  assert list(train_dir.iterdir()) == []
  assert list(val_dir.iterdir()) == []
