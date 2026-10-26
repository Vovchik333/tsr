import csv
import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

CSV_COLUMNS = ['frame_id', 'weather', 'weather_confidence', 'detector', 'track_id',
               'x_min', 'y_min', 'x_max', 'y_max', 'class_id', 'confidence', 'final_class_id']


class ResultWriter:
    """Writes every processed frame as one FrameResult line (JSON Lines) and every detected sign as a CSV row.

    Only signs detected in the frame are written; a box the tracker only predicted is a display aid.
    Files are line-buffered, so the results survive the app being closed in the middle of a video.
    """

    def __init__(self, output_dir, video_path, names, write_json=True, write_csv=True):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f'{Path(video_path).stem}_{datetime.now():%Y%m%d-%H%M%S}'

        self.names = names
        self.json_file = None
        self.csv_file = None
        self.csv_writer = None

        if write_json:
            self.json_path = output_dir / f'{stem}.jsonl'
            self.json_file = open(self.json_path, 'w', encoding='utf-8', buffering=1)
        if write_csv:
            self.csv_path = output_dir / f'{stem}.csv'
            self.csv_file = open(self.csv_path, 'w', encoding='utf-8', newline='', buffering=1)
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(CSV_COLUMNS)

        logger.info('Writing results to %s', output_dir / stem)

    def write(self, result):
        signs = [sign for sign in result.signs if not sign['predicted']]

        if self.json_file is not None:
            frame = {
                'frame_id': result.frame_id,
                'weather': result.weather,
                'weather_confidence': round(result.weather_conf, 4),
                'detector': result.detector,
                'signs': [self._sign_json(sign) for sign in signs],
            }
            self.json_file.write(json.dumps(frame, ensure_ascii=False) + '\n')

        if self.csv_writer is not None:
            for sign in signs:
                final = sign['final_class_id']
                self.csv_writer.writerow([
                    result.frame_id, result.weather, round(result.weather_conf, 4), result.detector, sign['track_id'],
                    *sign['box'], sign['detected_class_id'], round(sign['detected_conf'], 4),
                    '' if final is None else final,
                ])

    def _sign_json(self, sign):
        return {
            'track_id': sign['track_id'],
            'box': [int(v) for v in sign['box']],
            'class_id': sign['detected_class_id'],
            'class_name': self.names[sign['detected_class_id']],
            'confidence': round(sign['detected_conf'], 4),
            'final_class_id': sign['final_class_id'],
        }

    def close(self):
        for file in (self.json_file, self.csv_file):
            if file is not None:
                file.close()
