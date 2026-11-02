import zlib

# ----------------------- image utils

def image_seed(items):
  return zlib.crc32('/'.join(map(str, items)).encode()) & 0xFFFFFFFF
