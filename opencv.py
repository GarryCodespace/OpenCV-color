import cv2
import numpy as np

FRAME_WIDTH = 1080
FRAME_HEIGHT = 720
SAMPLE_RADIUS = 28
MIN_COLOR_CONFIDENCE = 0.18


COLOR_RANGES = {
    "RED": ((0, 8), (172, 179)),
    "ORANGE": ((13, 24),),
    "YELLOW": ((25, 34),),
    "GREEN": ((35, 84),),
    "CYAN": ((85, 99),),
    "BLUE": ((100, 129),),
    "VIOLET": ((130, 159),),
    "PINK": ((160, 169),),
}


def classify_sample(sample_hsv, sample_bgr):
    hue = sample_hsv[:, 0]
    saturation = sample_hsv[:, 1]
    value = sample_hsv[:, 2]
    blue = sample_bgr[:, 0]
    green = sample_bgr[:, 1]
    red = sample_bgr[:, 2]
    pixel_count = len(sample_hsv)

    dark_score = np.count_nonzero(value < 50) / pixel_count
    bright_desaturated_score = np.count_nonzero((saturation < 35) & (value > 185)) / pixel_count
    gray_score = np.count_nonzero((saturation < 35) & (value >= 50) & (value <= 185)) / pixel_count
    tan_score = (
        np.count_nonzero((hue >= 0) & (hue <= 24) & (saturation >= 25) & (saturation <= 115) & (value >= 85))
        / pixel_count
    )

    if dark_score > 0.6:
        color = "BLACK"
        confidence = dark_score
    elif bright_desaturated_score > 0.6:
        color = "WHITE"
        confidence = bright_desaturated_score
    elif gray_score > 0.6:
        color = "GRAY"
        confidence = gray_score
    elif tan_score > 0.5:
        color = "TAN"
        confidence = tan_score
    else:
        color_scores = {}
        saturated_visible = (saturation >= 55) & (value >= 60)

        for color_name, ranges in COLOR_RANGES.items():
            color_mask = np.zeros(pixel_count, dtype=bool)
            for low, high in ranges:
                color_mask |= (hue >= low) & (hue <= high)

            if color_name == "RED":
                color_mask &= (saturation >= 95) & (red > green * 1.25) & (red > blue * 1.5)

            color_scores[color_name] = np.count_nonzero(color_mask & saturated_visible) / pixel_count

        color, confidence = max(color_scores.items(), key=lambda item: item[1])

        if color == "ORANGE" and np.median(value) < 135:
            color = "BROWN"
        elif confidence < MIN_COLOR_CONFIDENCE:
            color = "UNKNOWN"

    median_hsv = np.median(sample_hsv, axis=0).astype(int)
    return color, median_hsv, confidence


cap = cv2.VideoCapture(
    0
)  # This allows the opencv to access your webcam, you can change it from 0 to any integer 1 or 2 if you are using another webcam or camera
cap.set(3, FRAME_WIDTH)
cap.set(4, FRAME_HEIGHT)
cap.set(10, 100)

while (
    True
):  # we are using a loop, because we get a stream of images called frames and by using loop we can convert them into continuous stream i.e. video
    success, img = cap.read()
    if not success:
        break

    hsv_img = cv2.cvtColor(
        img, cv2.COLOR_BGR2HSV
    )  # converting the image captured from rgb format to hsv format as it is easier to do color detection on it
    height, width, _ = img.shape

    cx = int(width / 2)
    cy = int(height / 2)

    radius = min(SAMPLE_RADIUS, cx, cy, width - cx - 1, height - cy - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)

    sample_hsv = hsv_img[mask == 255]
    sample_bgr = img[mask == 255]
    color, median_hsv, confidence = classify_sample(sample_hsv, sample_bgr)
    hue_val, sat_val, val_val = median_hsv
    b, g, r = np.median(sample_bgr, axis=0).astype(int)

    cv2.circle(img, (cx, cy), radius, (0, 255, 0), 2)
    cv2.circle(img, (cx, cy), 2, (0, 255, 0), -1)
    cv2.rectangle(img, (cx - 220, 10), (cx + 220, 125), (255, 255, 255), -1)
    cv2.putText(
        img,
        color,
        (cx - 200, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.4,
        (int(b), int(g), int(r)),
        5,
    )
    cv2.putText(
        img,
        f"HSV {hue_val}, {sat_val}, {val_val}  {confidence:.0%}",
        (cx - 200, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (30, 30, 30),
        2,
    )

    cv2.imshow("Video", img)
    if cv2.waitKey(1) & 0xFF == ord(
        "q"
    ):  # this lines tells opencv to exit out of while loop when q is pressed
        break

cap.release()
cv2.destroyAllWindows()
