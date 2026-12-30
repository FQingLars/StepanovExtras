# Учебные задачи по Python: обработка изображений и машинное обучение

В репозитории собраны **шесть самостоятельных учебных задач**. Каждая тема лежит в отдельной папке и содержит:

- `README.md` — теория «на пальцах», описание датасета, алгоритма и ограничений;
- `*.ipynb` — Jupyter Notebook с такими же пояснениями в markdown, минимальной реализацией и визуализациями.

Ноутбуки уже исполнены: графики и результаты сохранены внутри `.ipynb`, поэтому их можно смотреть прямо на GitHub. Все датасеты загружаются или генерируются **кодом ноутбука** — вручную ничего скачивать не нужно.

## Содержание

| № | Папка | Тема | Датасет | Ноутбук |
|---|-------|------|---------|---------|
| 1 | [`01_otsu`](01_otsu/) | Бинаризация изображения методом Оцу | `sklearn.datasets.load_digits` (встроенный) | [`otsu.ipynb`](01_otsu/otsu.ipynb) |
| 2 | [`02_freeman_chain_code`](02_freeman_chain_code/) | Цепной код Фримена | синтетические фигуры + `load_digits` | [`freeman_chain_code.ipynb`](02_freeman_chain_code/freeman_chain_code.ipynb) |
| 3 | [`03_1nn_2d`](03_1nn_2d/) | Классификация 1NN на двумерной плоскости | `sklearn.datasets.load_iris` (встроенный) | [`1nn_2d.ipynb`](03_1nn_2d/1nn_2d.ipynb) |
| 4 | [`04_hough_transform`](04_hough_transform/) | Преобразование Хафа | синтетическое изображение с прямыми и шумом | [`hough_transform.ipynb`](04_hough_transform/hough_transform.ipynb) |
| 5 | [`05_naive_bayes_spam`](05_naive_bayes_spam/) | Спам-фильтр на наивном Байесе | UCI SMS Spam Collection (автоскачивание) | [`naive_bayes_spam.ipynb`](05_naive_bayes_spam/naive_bayes_spam.ipynb) |
| 6 | [`06_radon_transform`](06_radon_transform/) | Линейное преобразование Радона | синтетический фантом `128 × 128` | [`radon_transform.ipynb`](06_radon_transform/radon_transform.ipynb) |

## Датасеты и откуда они берутся

| Задача | Датасет | Описание | Как подтягивается |
|--------|---------|----------|-------------------|
| Otsu | Optical Recognition of Handwritten Digits | 1797 изображений рукописных цифр `8 × 8`, 10 классов, яркость `0…16`. Встроен в `scikit-learn`. | `load_digits()` — без интернета, данные уже в библиотеке. |
| Цепной код Фримена | Синтетические фигуры + Digits | Квадрат, буква «Г», круг генерируются в коде; для реального примера берутся цифры `0` и `8` из `load_digits()`. | Фигуры создаются `numpy`, цифры — `load_digits()`. |
| 1NN | Iris (ирисы Фишера) | 150 цветков, 3 класса по 50 примеров, 4 признака. Мы берём длину и ширину лепестка — получается задача на плоскости. Встроен в `scikit-learn`. | `load_iris()` — без интернета. |
| Преобразование Хафа | Синтетическое изображение | `200 × 200`, 4 прямые с известными `(theta, rho)` и 350 случайных шумовых точек. | Генерируется кодом ноутбука. |
| Наивный Байес | SMS Spam Collection (UCI) | 5574 английских SMS: 4827 `ham` и 747 `spam`. | Ноутбук скачивает ZIP с UCI, распаковывает в `data/` и читает через `pandas`. |
| Преобразование Радона | Синтетический фантом | Изображение `128 × 128` из эллипсов, похожее на упрощённый медицинский снимок. | Генерируется кодом ноутбука. |

Подробное описание каждого датасета (что за данные, сколько примеров, почему подходят) находится в README соответствующей папки и в первых markdown-ячейках ноутбука.

> **Важно для GitHub:** папка `data/` добавлена в `.gitignore`. Сами данные в репозиторий не коммитятся. Ноутбук со спамом при запуске сам скачает датасет в `data/` рядом с собой, а остальные ноутбуки используют встроенные наборы `scikit-learn` или генерируют данные кодом.

## Быстрый старт

В проекте используется менеджер пакетов и окружений [`uv`](https://docs.astral.sh/uv/). Версия Python зафиксирована в `.python-version` (`3.13`), `uv` сам её подтянет при необходимости.

```bash
# 1. Установить зависимости и создать .venv
uv sync

# 2. Запустить JupyterLab
uv run jupyter lab
```

После запуска откройте нужный ноутбук в JupyterLab и выполняйте ячейки сверху вниз.

Можно переисполнить все ноутбуки из командной строки:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace 01_otsu/otsu.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 02_freeman_chain_code/freeman_chain_code.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 03_1nn_2d/1nn_2d.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 04_hough_transform/hough_transform.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 05_naive_bayes_spam/naive_bayes_spam.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace 06_radon_transform/radon_transform.ipynb
```

## Короткие скрипты для терминала

Для каждого задания рядом с ноутбуком лежит короткий текстовый скрипт `*_short.py` примерно на 20–30 строк. Он решает ту же задачу без графики и печатает результат в терминал:

| Задание | Скрипт | Запуск |
|---|---|---|
| Otsu | [`01_otsu/otsu_short.py`](01_otsu/otsu_short.py) | `uv run python 01_otsu/otsu_short.py` |
| Цепной код Фримена | [`02_freeman_chain_code/freeman_chain_code_short.py`](02_freeman_chain_code/freeman_chain_code_short.py) | `uv run python 02_freeman_chain_code/freeman_chain_code_short.py` |
| 1NN | [`03_1nn_2d/1nn_2d_short.py`](03_1nn_2d/1nn_2d_short.py) | `uv run python 03_1nn_2d/1nn_2d_short.py` |
| Преобразование Хафа | [`04_hough_transform/hough_transform_short.py`](04_hough_transform/hough_transform_short.py) | `uv run python 04_hough_transform/hough_transform_short.py` |
| Наивный Байес | [`05_naive_bayes_spam/naive_bayes_spam_short.py`](05_naive_bayes_spam/naive_bayes_spam_short.py) | `uv run python 05_naive_bayes_spam/naive_bayes_spam_short.py` |
| Преобразование Радона | [`06_radon_transform/radon_transform_short.py`](06_radon_transform/radon_transform_short.py) | `uv run python 06_radon_transform/radon_transform_short.py` |

## Зависимости

Все библиотеки лёгкие и перечислены в `pyproject.toml`:

- `numpy` — массивы и вычисления;
- `scipy` — только билинейный поворот `scipy.ndimage.rotate` в задаче про Радона;
- `scikit-learn` — встроенные датасеты, `MultinomialNB`, `CountVectorizer`, `KNeighborsClassifier` для проверки;
- `matplotlib` — графики;
- `pandas` — чтение таблицы SMS-датасета;
- `jupyterlab`, `nbconvert`, `ipykernel` — запуск и исполнение ноутбуков.

Основные алгоритмы (Otsu, цепной код, 1NN, Хаф, обратное проецирование Радона) реализованы вручную и занимают минимум кода. Готовые библиотечные реализации используются только там, где это естественно для учебной задачи: загрузка датасетов, `MultinomialNB` в спам-фильтре и сравнение 1NN с `scikit-learn`.

## Структура репозитория

```text
.
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── 01_otsu/
│   ├── README.md
│   ├── otsu.ipynb
│   └── otsu_short.py
├── 02_freeman_chain_code/
│   ├── README.md
│   ├── freeman_chain_code.ipynb
│   └── freeman_chain_code_short.py
├── 03_1nn_2d/
│   ├── README.md
│   ├── 1nn_2d.ipynb
│   └── 1nn_2d_short.py
├── 04_hough_transform/
│   ├── README.md
│   ├── hough_transform.ipynb
│   └── hough_transform_short.py
├── 05_naive_bayes_spam/
│   ├── README.md
│   ├── naive_bayes_spam.ipynb
│   └── naive_bayes_spam_short.py
└── 06_radon_transform/
    ├── README.md
    ├── radon_transform.ipynb
    └── radon_transform_short.py
```

## Как читать материалы

1. Откройте README нужной темы — там теория простыми словами и описание датасета.
2. Откройте ноутбук: markdown-ячейки повторяют и дополняют теорию, а код-ячейки показывают минимальную реализацию.
3. Запустите ноутбук сверху вниз, чтобы получить графики и числа заново.
