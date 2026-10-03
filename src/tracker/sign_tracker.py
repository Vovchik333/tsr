from pathlib import Path

from config.models_config import model
from tracker.weighted_voting import WeightedVoting

TRACKER_CONFIG = str(Path(__file__).parent / "bytetrack.yaml")

# ByteTrack needs the low-confidence boxes for its second matching stage,
# so the detector runs with a low threshold; bytetrack.yaml decides which boxes become tracks
TRACK_CONF = 0.1
# Frames a track can stay unseen before its votes are dropped (matches track_buffer)
MAX_UNSEEN_FRAMES = 30
# Frames a missed sign keeps its last box on screen
MAX_HELD_FRAMES = 5
# Overlap with a live box above which a held box counts as the same sign
HELD_OVERLAP_IOU = 0.3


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
        self.last_seen = {}
        self.last_sign = {}
        self.frame_idx = 0

    def update(self, frame):
        """Track signs on the next frame of a video and return the tracked ones."""
        result = model.track(
            frame,
            tracker=TRACKER_CONFIG,
            persist=True,
            imgsz=640,
            conf=TRACK_CONF,
            iou=0.5,
            # One box per sign: without it two classes can both be reported on the same sign
            agnostic_nms=True,
            verbose=False,
        )[0]

        self.frame_idx += 1

        if result.boxes and result.boxes.is_track:
            boxes = result.boxes.cpu().numpy()

            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].astype(int)
                conf = float(box.conf[0])
                track_id = int(box.id[0])

                cls = self.voting.vote(track_id, int(box.cls[0]), conf)
                self.last_seen[track_id] = self.frame_idx

                self.last_sign[track_id] = {
                    "box": [x1, y1, x2, y2],
                    "conf": conf,
                    "class_id": cls,
                    "track_id": track_id
                }

        self._forget_lost_tracks()

        # Signs missed for a few frames keep their last box instead of blinking
        live = [sign for track_id, sign in self.last_sign.items()
                if self.last_seen[track_id] == self.frame_idx]
        # A held box is dropped once a live track covers the same sign (track id switch)
        held = [sign for track_id, sign in self.last_sign.items()
                if 0 < self.frame_idx - self.last_seen[track_id] <= MAX_HELD_FRAMES
                and not any(_iou(sign["box"], other["box"]) > HELD_OVERLAP_IOU for other in live)]

        return live + held

    def reset(self):
        """Drop all tracks. Call it when the next frame does not follow the previous one."""
        predictor = model.predictor
        if predictor is not None and hasattr(predictor, "trackers"):
            for tracker in predictor.trackers:
                tracker.reset()

        self.voting.reset()
        self.last_seen.clear()
        self.last_sign.clear()
        self.frame_idx = 0

    def _forget_lost_tracks(self):
        lost = [track_id for track_id, seen in self.last_seen.items()
                if self.frame_idx - seen > MAX_UNSEEN_FRAMES]

        for track_id in lost:
            del self.last_seen[track_id]
            del self.last_sign[track_id]
            self.voting.forget(track_id)


sign_tracker = SignTracker()
