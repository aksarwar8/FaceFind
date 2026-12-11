"""Controlled camera motion independent of generic object motion and detector noise."""
import cv2
import numpy as np

from video_tracking.tracker import Detection


SHAPE = (216, 360)
SCENARIOS = ("horizontal", "vertical", "rotation", "zoom", "abrupt", "low_texture",
             "foreground_dominated", "cut")


def texture(rng):
    background = np.full(SHAPE, 45, np.uint8)
    for _ in range(320):
        x, y = rng.integers((0, 0), SHAPE[::-1])
        cv2.circle(background, (int(x), int(y)), int(rng.integers(1, 5)),
                   int(rng.integers(65, 230)), -1)
    return background


def transformed_box(matrix, box):
    x, y, w, h = box
    corners = np.array(((x, y), (x+w, y), (x, y+h), (x+w, y+h)))
    warped = corners @ matrix[:, :2].T + matrix[:, 2]
    return tuple(np.r_[warped.min(axis=0), warped.max(axis=0)])


def frames(seed, scenario):
    rng = np.random.default_rng(seed)
    height, width = SHAPE
    primary, alternate = texture(rng), texture(rng)
    old = np.eye(3)
    for i in range(70):
        phase = i / 6
        dx = 20 * np.sin(phase) if scenario == "horizontal" else 0
        dy = 20 * np.sin(phase) if scenario == "vertical" else 0
        angle = 13 * np.sin(phase) if scenario == "rotation" else 0
        scale = 1 + .2 * np.sin(phase) if scenario == "zoom" else 1
        if scenario in ("abrupt", "low_texture", "foreground_dominated"):
            dx = (0, 39, -30, 18)[(i//15) % 4]
            dy = (0, -6, 9, 4)[(i//15) % 4]
        matrix = cv2.getRotationMatrix2D((width/2, height/2), angle, scale)
        matrix[:, 2] += (dx, dy)
        canvas = alternate if scenario == "cut" and i >= 35 else primary
        if scenario == "low_texture":
            canvas = np.full(SHAPE, 45, np.uint8)
        gray = cv2.warpAffine(canvas, matrix, (width, height), borderValue=45)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if scenario == "foreground_dominated":
            # An independently moving textured screen obscures almost all background.
            foreground = np.roll(alternate, (5*i, 6*i), axis=(0, 1))
            image[12:-12, 12:-12] = cv2.cvtColor(foreground[12:-12, 12:-12], cv2.COLOR_GRAY2BGR)
        targets = [(65+1.5*i, 62, 32, 23), (253-1.6*i, 135, 38, 25)]
        id_start = 3 if scenario == "cut" and i >= 35 else 1
        truth, detections, world = {}, [], {}
        for key, box in enumerate(targets, id_start):
            xyxy = transformed_box(matrix, box)
            truth[key], world[key] = xyxy, box
            x1, y1, x2, y2 = map(round, xyxy)
            cv2.rectangle(image, (x1, y1), (x2, y2), (30, 180, 25), -1)
            if (i + key) % 19 not in (2, 3):
                candidate = np.array(xyxy) + rng.normal(0, .7, 4)
                detections.append(Detection(tuple(candidate), .43 if (i+key)%11 == 0 else .88))
        transform = (np.vstack((matrix, [0, 0, 1])) @ np.linalg.inv(old))[:2]
        old = np.vstack((matrix, [0, 0, 1]))
        yield image, truth, world, detections, transform, scenario == "cut" and i == 35
