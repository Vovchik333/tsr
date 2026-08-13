import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

WEIGHTS_SOURCE = './best_wrw.pth'
IMAGE_MODE = 'RGB'
TORCH_DEVICE = 'cpu'
MEAN_VALUES = [0.485, 0.456, 0.406]
STD_VALUES = [0.229, 0.224, 0.225]
CHECKPOINT_CLASSES_KEY = 'classes'
CHECKPOINT_STATE_DICT_KEY = 'model_state_dict'
IMAGE_SIZE = (224, 224)
DIMENSION = 1

class WeatherRecognition:
  def __init__(self, model=None, device=None):
    self.device = device
    checkpoint = torch.load(WEIGHTS_SOURCE, map_location=self.device)
    self.class_names = checkpoint[CHECKPOINT_CLASSES_KEY]

    print(f"\nLoaded class names: {self.class_names}")

    train_lables_length = len(self.class_names)
    model.fc = nn.Linear(model.fc.in_features, train_lables_length)

    model.load_state_dict(checkpoint[CHECKPOINT_STATE_DICT_KEY])

    self.model = model.to(self.device)
    self.model.eval()

    self.inference_transform = transforms.Compose([
      transforms.Resize(IMAGE_SIZE),
      transforms.ToTensor(),
      transforms.Normalize(mean=MEAN_VALUES,
                            std=STD_VALUES),
    ])

  def predict(self, image_path):
    img = Image.open(image_path).convert(IMAGE_MODE)
    img = self.inference_transform(img).unsqueeze(0).to(self.device)

    with torch.no_grad():
        logits = self.model(img)
        # .argmax(dim=1) - we have matrix where rows are array of probabilities, so the max probability is our clas
        pred_idx = logits.argmax(DIMENSION).item()
        confidence = torch.softmax(logits, dim=DIMENSION)[0, pred_idx].item()

    return self.class_names[pred_idx], confidence

wr = WeatherRecognition(
  model=models.resnet50(weights=None),
  device=torch.device(TORCH_DEVICE)
)
