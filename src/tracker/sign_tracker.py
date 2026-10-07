from pathlib import Path

from config.models_config import model
from tracker.weighted_voting import WeightedVoting

TRACKER_CONFIG = str(Path(__file__).parent / "bytetrack.yaml")

TRACK_CONF = 0.4
MIN_HITS = 3                # Detections a track needs before it is shown, filters out one-frame false positives
MAX_PREDICTED_FRAMES = 3    # Frames a missed sign is still shown at the position predicted by the tracker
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

def _overlaps_any(box, signs):
    return any(_iou(box, sign["box"]) > SAME_SIGN_IOU for sign in signs)

class SignTracker:
    def __init__(self):
        self.voting = WeightedVoting()
        self.tracks = {}

    def update(self, frame):
        result = model.track(
            frame,
            tracker=TRACKER_CONFIG,
            persist=True,
            imgsz=1280,
            conf=TRACK_CONF,
            iou=0.5,
            agnostic_nms=True,   # One box per sign: without it two classes can both be reported on the same sign
            verbose=False,
            device="mps"
        )[0]

        tracker = model.predictor.trackers[0]

        signs = self._detected_signs(result)
        signs += self._predicted_signs(tracker, signs, frame.shape)
        self._forget_removed(tracker)

        return signs

    def reset(self):
        predictor = model.predictor
        if predictor is not None and hasattr(predictor, "trackers"):
            for tracker in predictor.trackers:
                tracker.reset()

        self.voting.reset()
        self.tracks.clear()

    def _detected_signs(self, result):
        if not result.boxes or not result.boxes.is_track:
            return []

        signs = []

        for box in result.boxes.cpu().numpy():
            track_id = int(box.id[0])
            self._record_detection(track_id, int(box.cls[0]), float(box.conf[0]))

            if self._is_confirmed(track_id):
                signs.append(self._sign(track_id, list(box.xyxy[0].astype(int)), predicted=False))

        return signs

    def _predicted_signs(self, tracker, detected, frame_shape):
        signs = []

        for track in tracker.lost_stracks:
            track_id = int(track.track_id)
            frames_lost = tracker.frame_id - track.end_frame
            box = [int(v) for v in track.xyxy]

            if self._is_missed(track_id, frames_lost, box, detected, frame_shape):
                signs.append(self._sign(track_id, box, predicted=True))

        return signs

    def _is_missed(self, track_id, frames_lost, box, detected, frame_shape):
        if not self._is_confirmed(track_id):
            return False
        if frames_lost > MAX_PREDICTED_FRAMES:
            return False
        if _touches_border(box, frame_shape):
            return False
        if _overlaps_any(box, detected):
            return False

        return True

    def _is_confirmed(self, track_id):
        return track_id in self.tracks and self.tracks[track_id]["hits"] >= MIN_HITS

    def _record_detection(self, track_id, class_id, conf):
        self.voting.vote(track_id, class_id, conf)

        if track_id not in self.tracks:
            self.tracks[track_id] = {"hits": 1, "conf": conf}
            return

        track = self.tracks[track_id]
        track["hits"] += 1
        track["conf"] = CONF_SMOOTHING * conf + (1 - CONF_SMOOTHING) * track["conf"]

    def _sign(self, track_id, box, predicted):
        return {
            "box": box,
            "conf": self.tracks[track_id]["conf"],
            "class_id": self.voting.winner(track_id),
            "track_id": track_id,
            "predicted": predicted
        }

    def _forget_removed(self, tracker):
        alive = {track.track_id for track in tracker.tracked_stracks + tracker.lost_stracks}

        for track_id in self.tracks.keys() - alive:
            del self.tracks[track_id]
            self.voting.forget(track_id)


sign_tracker = SignTracker()
