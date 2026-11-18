import math
from collections import defaultdict, deque

VOTE_WEIGHTS = ('s_q', 's', 'equal')   # w = detector conf · weather conf (the method), detector conf only, one vote each


class WeightedVoting:
    def __init__(self, window: int, switch_frames: int, adaptive_switch: bool, weight: str = 's_q'):
        # window: N, most recent observations kept per track; the class is locked after N of them.
        # switch_frames: M, consecutive frames another class must be the candidate to replace the locked one
        self.window = window
        self.switch_frames = switch_frames
        self.adaptive_switch = adaptive_switch
        if weight not in VOTE_WEIGHTS:
            raise ValueError(f'voting.weight must be one of {VOTE_WEIGHTS}, got {weight}')
        self.weight = weight
        self.buffers = defaultdict(lambda: deque(maxlen=window))
        self.locks = {}
        self.challengers = {}   # track_id -> (class_id, consecutive frames it has been the candidate)

    def vote(self, track_id: int, class_id: int, detector_conf: float, weather_conf: float) -> int:
        self.buffers[track_id].append((class_id, self._weight(detector_conf, weather_conf)))
        self._update_lock(track_id, self.required_frames(weather_conf))

        return self.winner(track_id)

    def _weight(self, detector_conf: float, weather_conf: float) -> float:
        if self.weight == 's_q':
            return detector_conf * weather_conf
        if self.weight == 's':
            return detector_conf

        return 1.0

    def winner(self, track_id: int) -> int:
        if track_id in self.locks:
            return self.locks[track_id]

        return self._candidate(track_id)

    def final(self, track_id: int):
        return self.locks.get(track_id)

    def required_frames(self, weather_conf: float) -> int:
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
