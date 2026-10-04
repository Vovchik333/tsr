from pathlib import Path

from config.models_config import model
from tracker.weighted_voting import WeightedVoting

TRACKER_CONFIG = str(Path(__file__).parent / "bytetrack.yaml")

TRACK_CONF = 0.4
# Frames a track can stay unseen before its state is dropped (matches track_buffer)
MAX_UNSEEN_FRAMES = 30
# Detections a track needs before it is shown, filters out one-frame false positives
MIN_HITS = 3
# Frames a missed sign is still shown at the position predicted by the tracker
MAX_PREDICTED_FRAMES = 3
# Overlap with a detected box above which a predicted box counts as the same sign
SAME_SIGN_IOU = 0.3
# Weight of the newest detection in the confidence shown on the label
CONF_SMOOTHING = 0.3


def _iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0

    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection

    return intersection / union


class SignTracker:
    def __init__(self):
        self.voting = WeightedVoting()
        self.hits = {}
        self.conf = {}
        self.last_seen = {}
        self.frame_idx = 0

    def update(self, frame):
        """Track signs on the next frame of a video and return the confirmed ones."""
        result = model.track(
            frame,
            tracker=TRACKER_CONFIG,
            persist=True,
            imgsz=1280,
            conf=TRACK_CONF,
            iou=0.5,
            # One box per sign: without it two classes can both be reported on the same sign
            agnostic_nms=True,
            verbose=False,
            device="mps"
        )[0]

        self.frame_idx += 1
        signs = []

        if result.boxes and result.boxes.is_track:
            boxes = result.boxes.cpu().numpy()

            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].astype(int)
                conf = float(box.conf[0])
                track_id = int(box.id[0])

                cls = self.voting.vote(track_id, int(box.cls[0]), conf)
                self.hits[track_id] = self.hits.get(track_id, 0) + 1
                self.conf[track_id] = self._smooth_conf(track_id, conf)
                self.last_seen[track_id] = self.frame_idx

                if self.hits[track_id] < MIN_HITS:
                    continue

                signs.append({
                    "box": [x1, y1, x2, y2],
                    "conf": self.conf[track_id],
                    "class_id": cls,
                    "track_id": track_id,
                    "predicted": False
                })

        signs += self._predicted_signs(signs, frame.shape)
        self._forget_lost_tracks()

        return sorted(signs, key=lambda sign: sign["track_id"])

    def reset(self):
        """Drop all tracks. Call it when the next frame does not follow the previous one."""
        predictor = model.predictor
        if predictor is not None and hasattr(predictor, "trackers"):
            for tracker in predictor.trackers:
                tracker.reset()

        self.voting.reset()
        self.hits.clear()
        self.conf.clear()
        self.last_seen.clear()
        self.frame_idx = 0

    def _smooth_conf(self, track_id, conf):
        if track_id not in self.conf:
            return conf

        return CONF_SMOOTHING * conf + (1 - CONF_SMOOTHING) * self.conf[track_id]

    def _predicted_signs(self, detected, frame_shape):
        """Confirmed signs the detector missed on this frame, at their Kalman-predicted position."""
        height, width = frame_shape[:2]
        tracker = model.predictor.trackers[0]
        signs = []

        for track in tracker.lost_stracks:
            track_id = int(track.track_id)
            if self.hits.get(track_id, 0) < MIN_HITS:
                continue
            if tracker.frame_id - track.end_frame > MAX_PREDICTED_FRAMES:
                continue

            x1, y1, x2, y2 = (int(v) for v in track.xyxy)
            # A sign touching the border is leaving the frame, not being missed
            if x1 <= 0 or y1 <= 0 or x2 >= width - 1 or y2 >= height - 1:
                continue
            # The sign is already detected under another track id
            if any(_iou([x1, y1, x2, y2], sign["box"]) > SAME_SIGN_IOU for sign in detected):
                continue

            signs.append({
                "box": [x1, y1, x2, y2],
                "conf": self.conf[track_id],
                "class_id": self.voting.winner(track_id),
                "track_id": track_id,
                "predicted": True
            })

        return signs

    def _forget_lost_tracks(self):
        lost = [track_id for track_id, seen in self.last_seen.items()
                if self.frame_idx - seen > MAX_UNSEEN_FRAMES]

        for track_id in lost:
            del self.last_seen[track_id]
            del self.hits[track_id]
            del self.conf[track_id]
            self.voting.forget(track_id)


sign_tracker = SignTracker()
