from collections import defaultdict


class WeightedVoting:
    """Per-track class vote: every frame adds the detection confidence to its class,
    older votes fade by `decay`, and the class with the highest score wins."""

    def __init__(self, decay: float = 0.9):
        self.decay = decay
        self.scores = defaultdict(lambda: defaultdict(float))

    def vote(self, track_id: int, class_id: int, confidence: float) -> int:
        scores = self.scores[track_id]
        for cls in scores:
            scores[cls] *= self.decay
        scores[class_id] += confidence

        return self.winner(track_id)

    def winner(self, track_id: int) -> int:
        scores = self.scores[track_id]

        return max(scores, key=scores.get)

    def forget(self, track_id: int):
        self.scores.pop(track_id, None)

    def reset(self):
        self.scores.clear()
