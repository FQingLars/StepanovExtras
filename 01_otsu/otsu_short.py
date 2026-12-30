import numpy as np
from sklearn.datasets import load_digits


def otsu_threshold(image):
    hist = np.bincount(image.astype(int).ravel(), minlength=17).astype(float)
    total = hist.sum()
    w0 = np.cumsum(hist)
    w1 = total - w0
    levels = np.arange(17)
    sum0 = np.cumsum(hist * levels)
    mu0 = sum0 / np.maximum(w0, 1)
    mu1 = (sum0[-1] - sum0) / np.maximum(w1, 1)
    variance = w0 * w1 * (mu0 - mu1) ** 2
    return int(np.argmax(variance))


image = load_digits().images[0]
threshold = otsu_threshold(image)
binary = image > threshold
print("Порог Оцу:", threshold)
print("Доля пикселей объекта:", round(float(binary.mean()), 3))
for row in binary:
    print("".join("#" if pixel else "." for pixel in row))
