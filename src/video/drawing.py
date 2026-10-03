import cv2

from config.models_config import model
from .constants import COLOR, TEXT_COLOR

FONT = cv2.FONT_HERSHEY_SIMPLEX


def sign_label(sign):
    return f"{model.names[sign['class_id']]} {sign['conf'] * 100:.0f}%"


def draw_signs(frame, signs):
    """Draw every sign as a box with a class label, sized to the frame resolution."""
    height, width = frame.shape[:2]
    line_width = max(2, round(min(height, width) / 360))
    font_scale = max(0.5, min(height, width) / 1200)
    font_width = max(1, line_width - 1)
    padding = line_width + 2

    for sign in signs:
        x1, y1, x2, y2 = sign['box']
        label = sign_label(sign)

        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR, line_width)

        (text_w, text_h), baseline = cv2.getTextSize(label, FONT, font_scale, font_width)
        label_w = text_w + 2 * padding
        label_h = text_h + baseline + 2 * padding

        # The label sits above the box, or below it when there is no room at the top
        label_x = min(max(x1, 0), max(width - label_w, 0))
        label_y = y1 - label_h if y1 - label_h >= 0 else min(y2, height - label_h)

        cv2.rectangle(frame, (label_x, label_y), (label_x + label_w, label_y + label_h), COLOR, cv2.FILLED)
        cv2.putText(frame, label, (label_x + padding, label_y + padding + text_h),
                    FONT, font_scale, TEXT_COLOR, font_width, cv2.LINE_AA)
