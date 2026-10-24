"""Process a video without the UI: write JSON Lines and CSV results and log the speed of every block.

    python src/process_video.py test_videos/fog_day.mp4 --max-frames 600
"""
import argparse
import logging
import sys
import time
from collections import Counter, defaultdict

import cv2

from config.logging_setup import setup_logging
from config.settings import DEFAULT_CONFIG, check_model_files, load_settings

logger = logging.getLogger('process_video')

def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('video')
  parser.add_argument('--config', default=DEFAULT_CONFIG)
  parser.add_argument('--start', type=int, default=0, help='First frame to process')
  parser.add_argument('--max-frames', type=int, default=None, help='Stop after this many frames')
  args = parser.parse_args()

  settings = load_settings(args.config)
  setup_logging(settings['paths']['log_dir'])

  missing = check_model_files(settings)
  if missing:
    logger.error('Model files not found: %s', ', '.join(missing))
    sys.exit(1)

  from video.app_pipeline import AppPipeline
  from video.result_writer import ResultWriter

  pipeline = AppPipeline(settings)

  cap = cv2.VideoCapture(args.video)
  if not cap.isOpened():
    logger.error('Could not open video %s', args.video)
    sys.exit(1)
  cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

  output = settings['output']
  writer = ResultWriter(settings['paths']['output_dir'], args.video, pipeline.names, output['json'], output['csv'])

  timings = defaultdict(float)
  bn_sets = Counter()
  frames = 0
  skipped = 0
  frame_idx = args.start
  start = time.perf_counter()

  while args.max_frames is None or frames + skipped < args.max_frames:
    ret, frame = cap.read()
    if not ret:
      break

    try:
      result = pipeline.pipeline(frame, frame_idx)
      writer.write(result)
    except Exception:
      logger.exception('Frame %d could not be processed, skipped', frame_idx)
      skipped += 1
    else:
      frames += 1
      bn_sets[result.bn_set] += 1
      for block, seconds in result.timings.items():
        timings[block] += seconds

    frame_idx += 1

  elapsed = time.perf_counter() - start
  cap.release()
  writer.close()

  if frames:
    per_block = ', '.join(f'{block} {seconds / frames * 1000:.1f} ms' for block, seconds in timings.items())
    logger.info('Processed %d frames (%d skipped) in %.1f s, %.1f FPS; per frame: %s',
                frames, skipped, elapsed, frames / elapsed, per_block)
    logger.info('Frames per BN-statistics set: %s', dict(bn_sets))

if __name__ == '__main__':
  main()
