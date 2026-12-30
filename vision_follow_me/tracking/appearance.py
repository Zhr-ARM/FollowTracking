import numpy as np
import cv2

def appearance(frame, box):
    x1, y1, x2, y2 = map(int, box)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    tiny = cv2.resize(roi, (24, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(tiny, cv2.COLOR_BGR2HSV)
    features = []
    for part in (hsv[3:16, 4:20], hsv[16:29, 4:20]):
        hs = cv2.calcHist([part], [0, 1], None, [12, 8], [0, 180, 0, 256]).ravel()
        value = cv2.calcHist([part], [2], None, [8], [0, 256]).ravel()
        features.extend((hs / hs.sum(), value / value.sum()))
    # Retain coarse colour layout: e.g. same colours, different stripe order.
    grid = cv2.resize(tiny[3:29, 4:20], (2, 6), interpolation=cv2.INTER_AREA)
    return np.concatenate([np.concatenate(features) / 4,
                           grid.ravel().astype(np.float32) / 255])


def appearance_distance(a, b):
    if a is None or b is None:
        return 1.0
    hist = cv2.compareHist(a[:-36], b[:-36], cv2.HISTCMP_BHATTACHARYYA)
    layout = cv2.norm(a[-36:], b[-36:]) / 6
    return .70 * hist + .30 * layout
