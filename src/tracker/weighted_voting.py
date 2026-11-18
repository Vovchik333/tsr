from collections import defaultdict, deque

VOTE_WEIGHTS = ('s', 'equal')   # w = detector conf (the method), or one vote per frame (plain majority)


class WeightedVoting:
    def __init__(self, window: int, switch_frames: int, weight: str = 's'):
        # window: N, most recent observations kept per track; the class is locked after N of them.
        # switch_frames: M, consecutive frames another class must be the candidate to replace the locked one
        self.window = window
        self.switch_frames = switch_frames
        if weight not in VOTE_WEIGHTS:
            raise ValueError(f'voting.weight must be one of {VOTE_WEIGHTS}, got {weight}')
        self.weight = weight
        self.buffers = defaultdict(lambda: deque(maxlen=window))
        self.locks = {}
        self.challengers = {}   # track_id -> (class_id, consecutive frames it has been the candidate)

    def vote(self, track_id: int, class_id: int, detector_conf: float) -> int:
        self.buffers[track_id].append((class_id, detector_conf if self.weight == 's' else 1.0))
        self._update_lock(track_id)

        return self.winner(track_id)

    def winner(self, track_id: int) -> int:
        if track_id in self.locks:
            return self.locks[track_id]

        return self._candidate(track_id)

    def final(self, track_id: int):
        return self.locks.get(track_id)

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

    def _update_lock(self, track_id: int):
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

        if frames >= self.switch_frames:
            self.locks[track_id] = candidate
            self.challengers.pop(track_id, None)
        else:
            self.challengers[track_id] = (candidate, frames)
