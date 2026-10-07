WEIGHTS_SOURCE = './best_wrw.pth'

CHECKPOINT_CLASSES_KEY = 'classes'
CHECKPOINT_STATE_DICT_KEY = 'model_state_dict'
CHECKPOINT_ARCHITECTURE_KEY = 'architecture'
DEFAULT_ARCHITECTURE = 'resnet50'

IMAGE_MODE = 'RGB'
IMAGE_SIZE = (224, 224)

MEAN_VALUES = [0.485, 0.456, 0.406]
STD_VALUES = [0.229, 0.224, 0.225]

TORCH_DEVICE = 'mps'

# The weather model runs on one frame out of this many, the result is reused in between
WEATHER_CHECK_INTERVAL = 60

DIMENSION = 1

# Mean frame brightness (0-255) below this value is night
NIGHT_BRIGHTNESS_THRESHOLD = 70
BRIGHTNESS_SMOOTHING = 0.1
