import numpy as np
from scipy.ndimage import rotate

size = 64
yy, xx = np.mgrid[:size, :size]
cx = cy = (size - 1) / 2
phantom = (((xx - cx) / 20) ** 2 + ((yy - cy) / 28) ** 2 <= 1).astype(float)
phantom[((xx - cx) / 8) ** 2 + ((yy - cy) / 10) ** 2 <= 1] = 0.4
pad = int(np.ceil(np.hypot(size, size) / 2))
angles = np.arange(0, 180, 5)


def radon(image):
    image = np.pad(image, pad)
    return np.stack([rotate(image, -a, reshape=False, order=1).sum(axis=0) for a in angles])


f, g = radon(phantom), radon(np.fliplr(phantom))
error = np.abs(radon(0.6 * phantom + 0.4 * np.fliplr(phantom)) - (0.6 * f + 0.4 * g)).max()
print("Форма синуграммы:", f.shape)
print("Максимальная ошибка линейности:", f"{error:.2e}")
recon = sum(rotate(np.tile(p, (f.shape[1], 1)), a, reshape=False, order=1) for p, a in zip(f, angles))
recon = (recon * np.pi / (2 * len(angles)))[pad:-pad, pad:-pad]
print("Корреляция с фантомом:", round(float(np.corrcoef(phantom.ravel(), recon.ravel())[0, 1]), 3))
