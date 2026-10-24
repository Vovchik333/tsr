import logging

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from classifier.constants import *
from config.settings import WEATHER_CONDITIONS

logger = logging.getLogger(__name__)

def build_model(architecture, classes_number):
  if architecture == 'mobilenet_v3_small':
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, classes_number)
  elif architecture == 'mobilenet_v3_large':
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, classes_number)
  else:
    raise ValueError(f'Unknown weather model architecture: {architecture}')

  return model

class WeatherRecognition:
  def __init__(self, weights_path, device, class_map):
    self.device = torch.device(device)
    checkpoint = torch.load(weights_path, map_location=self.device)
    checkpoint_classes = checkpoint[CHECKPOINT_CLASSES_KEY]

    # Checkpoint classes may be named differently from the conditions of the method (normal -> clear)
    conditions = [class_map.get(name, name) for name in checkpoint_classes]
    if sorted(conditions) != sorted(WEATHER_CONDITIONS):
      raise ValueError(f'Classifier classes {checkpoint_classes} do not map to {list(WEATHER_CONDITIONS)}')
    # Probabilities are returned in the order of WEATHER_CONDITIONS, whatever the checkpoint order is
    self.order = [conditions.index(condition) for condition in WEATHER_CONDITIONS]

    self.temperature = float(checkpoint.get(CHECKPOINT_TEMPERATURE_KEY, 1.0))
    if CHECKPOINT_TEMPERATURE_KEY not in checkpoint:
      logger.warning('Classifier checkpoint has no temperature, probabilities are not calibrated (T = 1)')

    architecture = checkpoint.get(CHECKPOINT_ARCHITECTURE_KEY)
    logger.info('Loaded weather classifier %s, classes %s, T = %.3f', architecture, checkpoint_classes, self.temperature)

    model = build_model(architecture, len(checkpoint_classes))
    model.load_state_dict(checkpoint[CHECKPOINT_STATE_DICT_KEY])

    self.model = model.to(self.device)
    self.model.eval()

    self.inference_transform = transforms.Compose([
      transforms.Resize(IMAGE_SIZE),
      transforms.ToTensor(),
      transforms.Normalize(mean=MEAN_VALUES,
                            std=STD_VALUES),
    ])

  def predict(self, image):
    """Calibrated probabilities softmax(z / T) of an RGB frame, in the order of WEATHER_CONDITIONS."""
    img = Image.fromarray(image)
    img = self.inference_transform(img).unsqueeze(0).to(self.device)

    with torch.no_grad():
        logits = self.model(img)
        probabilities = torch.softmax(logits / self.temperature, dim=DIMENSION)[0].cpu().numpy()

    return probabilities[self.order]
