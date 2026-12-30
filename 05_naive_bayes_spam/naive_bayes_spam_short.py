import io
import urllib.request
import zipfile

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
with urllib.request.urlopen(URL) as response:
    archive = zipfile.ZipFile(io.BytesIO(response.read()))
    raw = archive.read("SMSSpamCollection").decode("utf-8")
rows = [line.split("\t", 1) for line in raw.splitlines() if "\t" in line]
labels, texts = zip(*rows)
y = [int(label == "spam") for label in labels]
X_train, X_test, y_train, y_test = train_test_split(
    texts, y, test_size=0.2, random_state=42, stratify=y
)
vectorizer = CountVectorizer(stop_words="english")
model = MultinomialNB().fit(vectorizer.fit_transform(X_train), y_train)
predictions = model.predict(vectorizer.transform(X_test))
print("Размер датасета:", len(texts))
print("Accuracy:", round(float(accuracy_score(y_test, predictions)), 4))
message = "Congratulations! You won a free prize, call now"
print("Пример:", message)
print("Предсказание:", "spam" if model.predict(vectorizer.transform([message]))[0] else "ham")
