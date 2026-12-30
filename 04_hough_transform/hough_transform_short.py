import numpy as np

size = 64
rows, cols = np.mgrid[:size, :size]
x, y = cols - size / 2, rows - size / 2
true_lines = [(0, 12), (90, -8), (45, 10)]
edges = np.zeros((size, size), dtype=bool)
for theta_deg, rho in true_lines:
    theta = np.deg2rad(theta_deg)
    edges |= np.abs(x * np.cos(theta) + y * np.sin(theta) - rho) < 0.8
rng = np.random.default_rng(42)
edges[rng.integers(0, size, 80), rng.integers(0, size, 80)] = True
ys, xs = np.nonzero(edges)
xc, yc = xs - size / 2, ys - size / 2
thetas = np.deg2rad(np.arange(180))
max_rho = int(np.ceil(np.hypot(size, size) / 2))
accumulator = np.zeros((2 * max_rho + 1, 180), dtype=int)
for index, theta in enumerate(thetas):
    rho = np.round(xc * np.cos(theta) + yc * np.sin(theta)).astype(int) + max_rho
    accumulator[:, index] += np.bincount(rho, minlength=len(accumulator))
work = accumulator.copy()
for _ in range(3):
    ri, ti = np.unravel_index(np.argmax(work), work.shape)
    print(f"Прямая: theta={int(np.rad2deg(thetas[ti]))}°, rho={ri - max_rho}, голосов={work[ri, ti]}")
    work[max(0, ri - 5):ri + 6, max(0, ti - 5):ti + 6] = 0
