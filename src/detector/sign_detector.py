import ast
import logging

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

logger = logging.getLogger(__name__)

NMS_IOU = 0.7       # IoU of the NMS, the Ultralytics default the detector was evaluated with
MAX_DETECTIONS = 300
LETTERBOX_COLOR = 114


def sign_labels(names, path):
    readable = {}
    if path.is_file():
        with open(path, encoding='utf-8') as file:
            readable = yaml.safe_load(file) or {}
    else:
        logger.warning('Sign names %s not found, the codes are shown', path)

    missing = [code for code in names.values() if code not in readable]
    if readable and missing:
        logger.warning('No readable name for %d classes: %s', len(missing), ', '.join(missing))

    return {class_id: readable.get(code, code) for class_id, code in names.items()}


class TorchModel:
    """The .pt detector through Ultralytics, on the device of the config."""

    def __init__(self, path, imgsz, conf, device):
        self.model = YOLO(str(path))
        self.names = self.model.names
        self.predict_args = dict(
            imgsz=imgsz,
            conf=conf,
            iou=NMS_IOU,
            # The one-to-many head with NMS, the head of every experiment (6_tsr_model_evaluation.ipynb)
            end2end=False,
            agnostic_nms=True,  # One box per sign, not one per class
            max_det=MAX_DETECTIONS,
            device=device,
            verbose=False,
        )
        self.description = f'{path.name} on {device} (imgsz {imgsz})'

    def warmup(self):
        self.detect(np.zeros((64, 64, 3), dtype=np.uint8))

    def detect(self, frame):
        return self.model.predict(frame, **self.predict_args)[0].boxes.cpu().numpy()


class CoreMLModel:
    """The Core ML export of the detector (.mlpackage), on the Neural Engine of a Mac.

    The export holds the network only (nms=False): the frame is letterboxed as Ultralytics does it, the raw output goes
    through the NMS of Ultralytics with the settings of TorchModel, so both give the same boxes up to FP16 rounding.
    """

    def __init__(self, path, imgsz, conf):
        try:
            import coremltools as ct
        except ImportError as error:
            raise ImportError(f'{path.name} needs coremltools (macOS only); on other systems set paths.detector '
                              'to models/all_weather.pt') from error

        self.model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        description = self.model.get_spec().description
        image = description.input[0].type.imageType
        self.input, self.output = description.input[0].name, description.output[0].name
        self.height, self.width = image.height, image.width
        self.names = ast.literal_eval(self.model.user_defined_metadata['names'])
        self.stride = int(self.model.user_defined_metadata['stride'])
        self.imgsz, self.conf = imgsz, conf
        self.checked_shapes = set()

        if self.model.user_defined_metadata.get('end2end') != 'False':
            raise ValueError(f'{path.name} is not an export of the one-to-many head: export it with end2end=False')
        if max(self.height, self.width) != imgsz:
            raise ValueError(f'{path.name} takes {self.width}x{self.height} images, config detector.imgsz is {imgsz}')
        self.description = f'{path.name} on the Neural Engine ({self.width}x{self.height})'

    def letterbox(self, frame):
        """Resized to fit the input with the aspect ratio kept, the rest filled with gray (as Ultralytics LetterBox)."""
        height, width = frame.shape[:2]
        ratio = min(self.height / height, self.width / width)
        new_height, new_width = round(height * ratio), round(width * ratio)
        top = round((self.height - new_height) / 2 - 0.1)
        left = round((self.width - new_width) / 2 - 0.1)

        image = np.full((self.height, self.width, 3), LETTERBOX_COLOR, dtype=np.uint8)
        image[top:top + new_height, left:left + new_width] = cv2.resize(frame, (new_width, new_height),
                                                                        interpolation=cv2.INTER_LINEAR)
        return image

    def warmup(self):
        self.detect(np.zeros((self.height, self.width, 3), dtype=np.uint8))

    def detect(self, frame):
        self._check_shape(frame.shape[:2])
        image = Image.fromarray(cv2.cvtColor(self.letterbox(frame), cv2.COLOR_BGR2RGB))
        prediction = torch.from_numpy(self.model.predict({self.input: image})[self.output])
        boxes = non_max_suppression(prediction, self.conf, NMS_IOU, agnostic=True, max_det=MAX_DETECTIONS)[0]
        boxes[:, :4] = scale_boxes((self.height, self.width), boxes[:, :4], frame.shape)

        return Boxes(boxes.numpy(), frame.shape[:2])

    def _check_shape(self, shape):
        """The input size is fixed. Warns once per frame size the .pt model would feed at another size (with its
        padding to the stride), e.g. 4:3 frames: they are scaled down more and small signs may be missed."""
        if shape in self.checked_shapes:
            return
        self.checked_shapes.add(shape)

        height, width = shape
        ratio = min(self.imgsz / height, self.imgsz / width)
        torch_input = tuple(int(np.ceil(round(side * ratio) / self.stride) * self.stride) for side in shape)
        if torch_input != (self.height, self.width):
            logger.warning('Frames of %dx%d are fed to the Core ML detector at its %dx%d input, the .pt detector would '
                           'take them at %dx%d: small signs may be missed', width, height, self.width, self.height,
                           torch_input[1], torch_input[0])


class SignDetector:
    def __init__(self, settings):
        detector = settings['detector']
        path = settings['paths']['detector']

        if path.suffix == '.mlpackage':
            self.model = CoreMLModel(path, detector['imgsz'], detector['conf'])
        else:
            self.model = TorchModel(path, detector['imgsz'], detector['conf'], settings['device'].ultralytics)

        self.names = self.model.names     # DFG codes, written to the output files
        self.labels_by_language = {language: sign_labels(self.names, path)
                                   for language, path in settings['paths']['sign_names'].items()}
        self.labels = self.labels_by_language.get('en', self.names)

        if len(self.names) != detector['num_classes']:
            raise ValueError(f'Detector has {len(self.names)} classes, config expects {detector["num_classes"]}')

        self.model.warmup()     # The first call loads the model onto the device, so the first frame is not slow

        logger.info('Detector ready: %s', self.model.description)

    def detect(self, frame):
        """Boxes of the signs in the frame: xyxy in frame pixels, conf, cls."""
        return self.model.detect(frame)
