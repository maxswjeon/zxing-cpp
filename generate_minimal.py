"""Generate minimal.png (blur sigma 1.4, regresses in zxing-cpp 3.1.1+) and control.png (blur sigma 1.0, decodes everywhere).

Dependencies: numpy, opencv-python-headless, segno.
"""
from pathlib import Path
import cv2
import numpy as np
import segno

OUTPUT = Path(__file__).resolve().parent
PAYLOAD = ('https://example.com/test-qr-regression-0123456789abcdefghijklmnopqrstuvwxyz' + '0123456789')[:74]
assert len(PAYLOAD.encode('ascii')) == 74


def render(blur_sigma=1.4, noise_sigma=15.0):
    qr = segno.make(PAYLOAD, version=5, error='m', mask=6, mode='byte', boost_error=False)
    modules = np.array(qr.matrix, dtype=np.float32)
    darkness = np.zeros((327, 331), dtype=np.float32)
    darkness[89:237, 91:239] = modules.repeat(4, axis=0).repeat(4, axis=1)
    darkness = cv2.GaussianBlur(darkness, (0, 0), blur_sigma)
    image = np.full(darkness.shape, 240.0) - 200 * darkness
    image += np.random.default_rng(2).normal(0, noise_sigma, image.shape)
    image = np.uint8(np.clip(image, 0, 255))
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


if __name__ == '__main__':
    for name, blur in [('minimal.png', 1.4), ('control.png', 1.0)]:
        path = OUTPUT / name
        assert cv2.imwrite(str(path), render(blur_sigma=blur))
        print(path)
