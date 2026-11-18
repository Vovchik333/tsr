import math

from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

from tracker.weighted_voting import WeightedVoting

SAME_SIGN_IOU = 0.3         # Overlap with a detected box above which a predicted box counts as the same sign
CONF_SMOOTHING = 0.3        # Weight of the newest detection in the confidence shown on the label

def _iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0

    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection

    return intersection / union

def _touches_border(box, frame_shape):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = box

    return x1 <= 0 or y1 <= 0 or x2 >= width - 1 or y2 >= height - 1

def _clip_box(box, frame_shape):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)

    return [min(max(x1, 0), width - 1), min(max(y1, 0), height - 1),
            min(max(x2, 0), width - 1), min(max(y2, 0), height - 1)]

def _overlaps_any(box, signs):
    return any(_iou(box, sign["box"]) > SAME_SIGN_IOU for sign in signs)

class SignTracker:
    def __init__(self, tracker_config, window, switch_frames, min_hits, max_predicted_frames, adaptive_switch,
                 adaptive_min_hits=False, vote_weight='s_q'):
        self.tracker = BYTETracker(args=IterableSimpleNamespace(**YAML.load(str(tracker_config))))
        self.voting = WeightedVoting(window, switch_frames, adaptive_switch, vote_weight)
        self.min_hits = min_hits
        self.adaptive_min_hits = adaptive_min_hits
        self.max_predicted_frames = max_predicted_frames
        self.tracks = {}

    def check_threshold(self, threshold):
        if threshold <= self.tracker.args.track_low_thresh:
            raise ValueError(f'Track threshold {threshold} must be above track_low_thresh '
                             f'{self.tracker.args.track_low_thresh}')

    def update(self, boxes, frame, weather_conf, track_thresh=None):
        if track_thresh is not None:
            self.tracker.args.track_high_thresh = track_thresh
            self.tracker.args.new_track_thresh = track_thresh

        tracks = self.tracker.update(boxes, frame)

        signs = self._detected_signs(tracks, boxes, frame.shape, weather_conf)
        signs += self._predicted_signs(signs, frame.shape)
        self._forget_removed()

        return signs

    def required_hits(self, weather_conf):
        """Detections a track needs before it is shown: min_hits, or ⌊min_hits / q_t + 0.5⌋ when adaptive."""
        if not self.adaptive_min_hits or weather_conf is None:
            return self.min_hits

        return math.floor(self.min_hits / weather_conf + 0.5)

    def reset(self):
        self.tracker.reset()
        self.voting.reset()
        self.tracks.clear()

    def _detected_signs(self, tracks, boxes, frame_shape, weather_conf):
        signs = []
        required_hits = self.required_hits(weather_conf)

        # Each row: x1, y1, x2, y2, track id, score, class, index of the detection it was matched to
        for row in tracks:
            track_id = int(row[4])
            detection = int(row[7])
            class_id = int(boxes.cls[detection])
            conf = float(boxes.conf[detection])

            self.voting.vote(track_id, class_id, conf, weather_conf)

            if track_id not in self.tracks:
                self.tracks[track_id] = {"hits": 1, "conf": conf, "confirmed": False}
            else:
                track = self.tracks[track_id]
                track["hits"] += 1
                track["conf"] = CONF_SMOOTHING * conf + (1 - CONF_SMOOTHING) * track["conf"]

            # Once shown, a track stays shown when q_t rises and lowers the required hits again
            track = self.tracks[track_id]
            track["confirmed"] = track["confirmed"] or track["hits"] >= required_hits

            if self._is_confirmed(track_id):
                box = _clip_box(boxes.xyxy[detection], frame_shape)
                signs.append(self._sign(track_id, box, predicted=False, detected_class=class_id, detected_conf=conf))

        return signs

    def _predicted_signs(self, detected, frame_shape):
        signs = []

        for track in self.tracker.lost_stracks:
            track_id = int(track.track_id)
            frames_lost = self.tracker.frame_id - track.end_frame
            box = [int(v) for v in track.xyxy]

            if self._is_missed(track_id, frames_lost, box, detected, frame_shape):
                signs.append(self._sign(track_id, box, predicted=True))

        return signs

    def _is_missed(self, track_id, frames_lost, box, detected, frame_shape):
        if not self._is_confirmed(track_id):
            return False
        if frames_lost > self.max_predicted_frames:
            return False
        if _touches_border(box, frame_shape):
            return False
        if _overlaps_any(box, detected):
            return False

        return True

    def _is_confirmed(self, track_id):
        return track_id in self.tracks and self.tracks[track_id]["confirmed"]

    def _sign(self, track_id, box, predicted, detected_class=None, detected_conf=None):
        return {
            "box": box,
            "conf": self.tracks[track_id]["conf"],
            "class_id": self.voting.winner(track_id),
            "final_class_id": self.voting.final(track_id),
            "detected_class_id": detected_class,    # Detector output of this frame, None for a predicted box
            "detected_conf": detected_conf,
            "track_id": track_id,
            "predicted": predicted
        }

    def _forget_removed(self):
        alive = {track.track_id for track in self.tracker.tracked_stracks + self.tracker.lost_stracks}

        for track_id in self.tracks.keys() - alive:
            del self.tracks[track_id]
            self.voting.forget(track_id)
