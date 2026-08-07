import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

WEIGHTS_SOURCE = './weather_recognition_weights.pth'

class WeatherRecognition:
  def __init__(self, model=None, device=None, class_names=None):
    self.class_names = class_names
    self.device = device

    train_lables_length = len(class_names)
    model.fc = nn.Linear(model.fc.in_features, train_lables_length)

    state_dict = torch.load(WEIGHTS_SOURCE, map_location=self.device)
    model.load_state_dict(state_dict)

    self.model = model.to(self.device)
    self.model.eval()

    self.inference_transform = transforms.Compose([
      transforms.Resize((224, 224)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])

  def predict(self, image_path):
    img = Image.open(image_path).convert("RGB")
    img = self.inference_transform(img).unsqueeze(0).to(self.device)

    with torch.no_grad():
        logits = self.model(img)
        pred_idx = logits.argmax(1).item()
        confidence = torch.softmax(logits, dim=1)[0, pred_idx].item()

    return self.class_names[pred_idx], confidence

wr = WeatherRecognition(
  model=models.resnet50(weights=None),
  device=torch.device('cpu'),
  class_names=['dew', 'fogsmog', 'frost', 'glaze', 'hail', 'lightning', 'rain', 'rainbow', 'rime', 'sandstorm', 'snow']
)
