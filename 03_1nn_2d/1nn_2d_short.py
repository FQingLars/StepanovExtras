import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data[:, 2:4], iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


def predict_1nn(point):
    distances = np.linalg.norm(X_train - point, axis=1)
    return y_train[np.argmin(distances)]


predictions = np.array([predict_1nn(point) for point in X_test])
new_point = np.array([4.8, 1.6])
print("Точность 1NN:", round(float((predictions == y_test).mean()), 4))
print("Новая точка:", new_point)
print("Класс ближайшего соседа:", iris.target_names[predict_1nn(new_point)])
