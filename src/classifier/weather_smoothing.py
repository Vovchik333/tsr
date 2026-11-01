from config.settings import WEATHER_CONDITIONS

class WeatherSmoothing:
  """Exponential moving average of the classifier probabilities: p̄_t = α·p_t + (1 − α)·p̄_{t−1}.

  Weather changes slowly, so one misclassified frame should not change the condition and the vote weight q_t.
  """

  def __init__(self, alpha):
    self.alpha = alpha
    self.probabilities = None

  def update(self, probabilities):
    if self.probabilities is None:
      self.probabilities = probabilities
    else:
      self.probabilities = self.alpha * probabilities + (1 - self.alpha) * self.probabilities

    return self.condition()

  def condition(self):
    """Recognised condition ĉ_t = argmax p̄_t and its confidence q_t = max p̄_t."""
    best = int(self.probabilities.argmax())
    return WEATHER_CONDITIONS[best], float(self.probabilities[best])

  def reset(self):
    self.probabilities = None
