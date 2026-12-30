import numpy as np
from sklearn.datasets import load_digits

CLOCK = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]


def chain_code(mask):
    padded = np.pad(mask, 1)
    start = tuple(int(v) for v in np.argwhere(padded)[0])
    current, back, code = start, (start[0], start[1] - 1), []
    while True:
        index = CLOCK.index((back[0] - current[0], back[1] - current[1]))
        for step in range(1, 9):
            dr, dc = CLOCK[(index + step) % 8]
            nxt = (current[0] + dr, current[1] + dc)
            if padded[nxt]:
                code.append(DIRS.index((dr, dc)))
                prev = CLOCK[(index + step - 1) % 8]
                back = (current[0] + prev[0], current[1] + prev[1])
                current = nxt
                break
        if current == start:
            return code


code = chain_code(load_digits().images[0] > 5)
print("Длина цепного кода:", len(code))
print("Код Фримена:", code)
