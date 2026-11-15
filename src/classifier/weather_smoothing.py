from config.settings import WEATHER_CONDITIONS

class WeatherSmoothing:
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
    best = int(self.probabilities.argmax())
    return WEATHER_CONDITIONS[best], float(self.probabilities[best])

  def reset(self):
    self.probabilities = None
