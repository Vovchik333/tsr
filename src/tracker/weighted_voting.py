from collections import defaultdict, deque

# Temporal stabilization from Mishra & Lone (2026), "Beyond Benchmarks: Continuous Edge Inference
# for Fine-Grained Roadside Perception", Sec. 4.5: confidence-weighted voting over a short window,
# plus a lock that keeps the label stable until clearly stronger evidence for another class appears.
WINDOW = 5              # T: most recent observations kept per track
LOCK_COUNT = 3          # tau: times a class must appear in the window before it can be locked
LOCK_CONF = 0.6         # delta: mean confidence a class must exceed to be locked
ESCAPE_MARGIN = 0.05    # Delta: how much more confident a new class must be to replace the locked one

class WeightedVoting:
    def __init__(
        self,
        window: int = WINDOW,
        lock_count: int = LOCK_COUNT,
        lock_conf: float = LOCK_CONF,
        escape_margin: float = ESCAPE_MARGIN
    ):
        self.lock_count = lock_count
        self.lock_conf = lock_conf
        self.escape_margin = escape_margin
        self.buffers = defaultdict(lambda: deque(maxlen=window))
        self.locks = {} 

    def vote(self, track_id: int, class_id: int, confidence: float) -> int:
        self.buffers[track_id].append((class_id, confidence))
        self._update_lock(track_id)

        return self.winner(track_id)

    def winner(self, track_id: int) -> int:
        if track_id in self.locks:
            return self.locks[track_id][0]

        return self._candidate(track_id)[0]

    def forget(self, track_id: int):
        self.buffers.pop(track_id, None)
        self.locks.pop(track_id, None)

    def reset(self):
        self.buffers.clear()
        self.locks.clear()

    def _candidate(self, track_id: int):
        scores = defaultdict(float)
        counts = defaultdict(int)

        for class_id, confidence in self.buffers[track_id]:
            scores[class_id] += confidence
            counts[class_id] += 1

        candidate = max(scores, key=scores.get)

        return candidate, counts[candidate], scores[candidate] / counts[candidate]

    def _update_lock(self, track_id: int):
        candidate, count, mean_conf = self._candidate(track_id)
        if count < self.lock_count:
            return

        if track_id not in self.locks:
            if mean_conf > self.lock_conf:
                self.locks[track_id] = (candidate, mean_conf)
            return

        locked, locked_conf = self.locks[track_id]
        if candidate != locked and mean_conf > locked_conf + self.escape_margin:
            self.locks[track_id] = (candidate, mean_conf)
