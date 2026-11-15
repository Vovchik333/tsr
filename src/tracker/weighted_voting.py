import math
from collections import defaultdict, deque

WINDOW = 5              # N: most recent observations kept per track; the class is locked after N of them
SWITCH_FRAMES = 3       # M: consecutive frames another class must be the candidate to replace the locked one

class WeightedVoting:
    def __init__(self, window: int = WINDOW, switch_frames: int = SWITCH_FRAMES, adaptive_switch: bool = False):
        self.window = window
        self.switch_frames = switch_frames
        self.adaptive_switch = adaptive_switch
        self.buffers = defaultdict(lambda: deque(maxlen=window))
        self.locks = {}
        self.challengers = {}   # track_id -> (class_id, consecutive frames it has been the candidate)

    def vote(self, track_id: int, class_id: int, detector_conf: float, weather_conf: float) -> int:
        self.buffers[track_id].append((class_id, detector_conf * weather_conf))
        self._update_lock(track_id, self.required_frames(weather_conf))

        return self.winner(track_id)

    def winner(self, track_id: int) -> int:
        """Class shown for the track: the locked one, or the current candidate before the lock."""
        if track_id in self.locks:
            return self.locks[track_id]

        return self._candidate(track_id)

    def final(self, track_id: int):
        """Locked class of the track, None until the track has N observations."""
        return self.locks.get(track_id)

    def required_frames(self, weather_conf: float) -> int:
        """M_t, consecutive frames a challenger must be the candidate to replace the locked class."""
        if not self.adaptive_switch:
            return self.switch_frames

        return math.floor(self.switch_frames / weather_conf + 0.5)

    def forget(self, track_id: int):
        self.buffers.pop(track_id, None)
        self.locks.pop(track_id, None)
        self.challengers.pop(track_id, None)

    def reset(self):
        self.buffers.clear()
        self.locks.clear()
        self.challengers.clear()

    def _candidate(self, track_id: int) -> int:
        scores = defaultdict(float)

        for class_id, weight in self.buffers[track_id]:
            scores[class_id] += weight

        return max(scores, key=scores.get)

    def _update_lock(self, track_id: int, required_frames: int):
        candidate = self._candidate(track_id)

        if track_id not in self.locks:
            if len(self.buffers[track_id]) >= self.window:
                self.locks[track_id] = candidate
            return

        if candidate == self.locks[track_id]:
            self.challengers.pop(track_id, None)
            return

        challenger, frames = self.challengers.get(track_id, (candidate, 0))
        frames = frames + 1 if challenger == candidate else 1

        if frames >= required_frames:
            self.locks[track_id] = candidate
            self.challengers.pop(track_id, None)
        else:
            self.challengers[track_id] = (candidate, frames)
