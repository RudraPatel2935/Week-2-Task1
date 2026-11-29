
import json
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# 1. Load dataset
with open("dataset/intent.json", "r", encoding="utf-8") as file:
    data = json.load(file)

X = []
y = []

# 2. Extract patterns and labels
for intent in data["intents"]:

    tag = intent["tag"]

    for pattern in intent["patterns"]:

        X.append(pattern)
        y.append(tag)


print("Total training sentences:", len(X))
print("Total intents:", len(set(y)))


# 3. Convert text into numerical features
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_vectorized = vectorizer.fit_transform(X)


# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. Train Logistic Regression
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# 6. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions) * 100

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))


# 7. Save model and vectorizer
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/intent_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")
