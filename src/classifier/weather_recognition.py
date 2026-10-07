import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from classifier.constants import *

def build_model(architecture, classes_number):
  if architecture == 'mobilenet_v3_large':
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, classes_number)
  elif architecture == 'resnet50':
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, classes_number)
  else:
    raise ValueError(f'Unknown weather model architecture: {architecture}')

  return model

class WeatherRecognition:
  def __init__(self, device=None):
    self.device = device
    checkpoint = torch.load(WEIGHTS_SOURCE, map_location=self.device)
    self.class_names = checkpoint[CHECKPOINT_CLASSES_KEY]
    # Checkpoints saved before the switch to MobileNetV3 have no architecture, they are ResNet50
    architecture = checkpoint.get(CHECKPOINT_ARCHITECTURE_KEY, DEFAULT_ARCHITECTURE)

    print(f"\nLoaded {architecture} with class names: {self.class_names}")

    model = build_model(architecture, len(self.class_names))
    model.load_state_dict(checkpoint[CHECKPOINT_STATE_DICT_KEY])

    self.model = model.to(self.device)
    self.model.eval()

    self.inference_transform = transforms.Compose([
      transforms.Resize(IMAGE_SIZE),
      transforms.ToTensor(),
      transforms.Normalize(mean=MEAN_VALUES,
                            std=STD_VALUES),
    ])

    self.reset()

  def reset(self):
    """Forget the last result. Call it when the next frame does not follow the previous one."""
    self.frames_until_check = 0
    self.last_prediction = None

  def predict(self, image):
    # Weather changes slowly, so the model runs once per WEATHER_CHECK_INTERVAL frames
    if self.frames_until_check > 0:
      self.frames_until_check -= 1
      return self.last_prediction

    img = Image.fromarray(image)
    img = self.inference_transform(img).unsqueeze(0).to(self.device)

    with torch.no_grad():
        logits = self.model(img)
        # .argmax(dim=1) - we have matrix where rows are array of probabilities, so the max probability is our clas
        pred_idx = logits.argmax(DIMENSION).item()
        confidence = torch.softmax(logits, dim=DIMENSION)[0, pred_idx].item()

    self.frames_until_check = WEATHER_CHECK_INTERVAL - 1
    self.last_prediction = self.class_names[pred_idx], confidence

    return self.last_prediction

wr = WeatherRecognition(device=torch.device(TORCH_DEVICE))
