from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

from tracker.weighted_voting import WeightedVoting

SAME_SIGN_IOU = 0.3         # Overlap with a detected box above which a predicted box counts as the same sign
# A new, not yet shown track whose box overlaps that of an older track in the same frame this much, is not smaller and
# has the same detector class, is the same sign: the detector gives some signs a second, larger box the class-agnostic
# NMS keeps (IoU under 0.7), e.g. a panel and both panels under a sign, or a sign without and with its frame.
# A smaller new box inside a larger older one is kept: it may be one of the signs the larger box covers
DUPLICATE_IOU = 0.5
CONF_SMOOTHING = 0.3        # Weight of the newest detection in the confidence shown on the label

def _iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0

    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection

    return intersection / union

def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])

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
    def __init__(self, tracker_config, window, switch_frames, min_hits, max_predicted_frames, vote_weight='s'):
        self.tracker = BYTETracker(args=IterableSimpleNamespace(**YAML.load(str(tracker_config))))
        self.voting = WeightedVoting(window, switch_frames, vote_weight)
        self.min_hits = min_hits
        self.max_predicted_frames = max_predicted_frames
        self.tracks = {}    # sign id (the id of its oldest track) -> hits, conf, confirmed
        self.aliases = {}   # track id of a duplicate -> sign id

    def check_threshold(self, threshold):
        if threshold <= self.tracker.args.track_low_thresh:
            raise ValueError(f'Track threshold {threshold} must be above track_low_thresh '
                             f'{self.tracker.args.track_low_thresh}')

    def update(self, boxes, frame, required_hits=None, track_thresh=None):
        """required_hits: detections a track needs before it is shown on this frame (min_hits when None)."""
        if track_thresh is not None:
            self.tracker.args.track_high_thresh = track_thresh
            self.tracker.args.new_track_thresh = track_thresh

        tracks = self.tracker.update(boxes, frame)

        signs = self._detected_signs(tracks, boxes, frame.shape, required_hits or self.min_hits)
        signs += self._predicted_signs(signs, frame.shape)
        self._forget_removed()

        return signs

    def reset(self):
        self.tracker.reset()
        self.voting.reset()
        self.tracks.clear()
        self.aliases.clear()

    def _sign_id(self, track_id):
        return self.aliases.get(track_id, track_id)

    def _merge_duplicates(self, rows):
        """Gives a new, not yet shown track that duplicates an older track in this frame the sign id of the older one."""
        rows = sorted(rows)
        for index, (track_id, class_id, box) in enumerate(rows):
            if track_id in self.aliases or self._is_confirmed(track_id):
                continue
            for older_id, older_class, older_box in rows[:index]:
                if (class_id == older_class and _area(box) >= _area(older_box)
                        and _iou(box, older_box) >= DUPLICATE_IOU):
                    sign_id = self._sign_id(older_id)
                    for alias, target in self.aliases.items():
                        if target == track_id:
                            self.aliases[alias] = sign_id
                    self.aliases[track_id] = sign_id
                    self.tracks.pop(track_id, None)
                    self.voting.forget(track_id)
                    break

    def _detected_signs(self, tracks, boxes, frame_shape, required_hits):
        signs = []

        # Each row: x1, y1, x2, y2, track id, score, class, index of the detection it was matched to
        rows = [(int(row[4]), int(row[7]), _clip_box(boxes.xyxy[int(row[7])], frame_shape)) for row in tracks]
        self._merge_duplicates([(track_id, int(boxes.cls[detection]), box) for track_id, detection, box in rows])

        # One detection per sign: that of the sign's own track when it is matched, else that of a duplicate
        detections = {}
        for track_id, detection, box in rows:
            sign_id = self._sign_id(track_id)
            if sign_id not in detections or track_id == sign_id:
                detections[sign_id] = (detection, box)

        for sign_id, (detection, box) in detections.items():
            class_id = int(boxes.cls[detection])
            conf = float(boxes.conf[detection])

            self.voting.vote(sign_id, class_id, conf)

            if sign_id not in self.tracks:
                self.tracks[sign_id] = {"hits": 1, "conf": conf, "confirmed": False}
            else:
                track = self.tracks[sign_id]
                track["hits"] += 1
                track["conf"] = CONF_SMOOTHING * conf + (1 - CONF_SMOOTHING) * track["conf"]

            # Once shown, a track stays shown when the weather changes and lowers the required hits again
            track = self.tracks[sign_id]
            track["confirmed"] = track["confirmed"] or track["hits"] >= required_hits

            if self._is_confirmed(sign_id):
                signs.append(self._sign(sign_id, box, predicted=False, detected_class=class_id, detected_conf=conf))

        return signs

    def _predicted_signs(self, detected, frame_shape):
        signs = []

        shown = {sign["track_id"] for sign in detected}

        for track in self.tracker.lost_stracks:
            sign_id = self._sign_id(int(track.track_id))
            frames_lost = self.tracker.frame_id - track.end_frame
            box = [int(v) for v in track.xyxy]

            if sign_id not in shown and self._is_missed(sign_id, frames_lost, box, detected, frame_shape):
                signs.append(self._sign(sign_id, box, predicted=True))
                shown.add(sign_id)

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
        alive = {int(track.track_id) for track in self.tracker.tracked_stracks + self.tracker.lost_stracks}
        alive_signs = {self._sign_id(track_id) for track_id in alive}

        for track_id in self.aliases.keys() - alive:
            del self.aliases[track_id]
        for sign_id in self.tracks.keys() - alive_signs:
            del self.tracks[sign_id]
            self.voting.forget(sign_id)
