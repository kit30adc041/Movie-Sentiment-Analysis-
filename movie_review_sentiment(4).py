"""
Movie Review Sentiment Analysis using NLP
Aim   : Identify whether a movie review is Positive or Negative using NLP.
Tools : Python, NLTK, Scikit-learn

Install once:  pip install nltk scikit-learn matplotlib
Run         :  python movie_review_sentiment.py
"""

import re

import matplotlib.pyplot as plt
import nltk
import numpy as np
from nltk.corpus import movie_reviews, stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# ---------------------------------------------------------------
# 1. Download NLTK data (only downloads the first time)
# ---------------------------------------------------------------
for package in ["movie_reviews", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(package, quiet=True)

# ---------------------------------------------------------------
# 2. Load the dataset (2000 reviews: 1000 positive, 1000 negative)
# ---------------------------------------------------------------
reviews = []
labels = []
for fileid in movie_reviews.fileids():
    reviews.append(movie_reviews.raw(fileid))
    labels.append(movie_reviews.categories(fileid)[0])  # 'pos' or 'neg'

print("Total reviews :", len(reviews))
print("Positive      :", labels.count("pos"))
print("Negative      :", labels.count("neg"))

# ---------------------------------------------------------------
# 3. Text cleaning and preprocessing
#    - lowercase
#    - remove numbers, punctuation, symbols
#    - remove stopwords (keep 'not', 'no', 'nor', 'never' because
#      they change the sentiment)
#    - lemmatization (movies -> movie)
# ---------------------------------------------------------------
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 1]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)


print("\nPreprocessing reviews...")
cleaned_reviews = [clean_text(r) for r in reviews]
y = np.array([1 if label == "pos" else 0 for label in labels])  # 1 = Positive, 0 = Negative

# ---------------------------------------------------------------
# 4. Feature extraction (TF-IDF) and train-test split
# ---------------------------------------------------------------
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = vectorizer.fit_transform(cleaned_reviews)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])

# ---------------------------------------------------------------
# 5. Train the classification models
# ---------------------------------------------------------------
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

nb_acc = accuracy_score(y_test, nb_model.predict(X_test))
lr_acc = accuracy_score(y_test, lr_model.predict(X_test))
print(f"\nNaive Bayes accuracy        : {nb_acc * 100:.2f}%")
print(f"Logistic Regression accuracy: {lr_acc * 100:.2f}%")

# ---------------------------------------------------------------
# 6. Evaluate the model
# ---------------------------------------------------------------
y_pred = lr_model.predict(X_test)
print("\nClassification Report (Logistic Regression):")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"]).plot(cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Confusion matrix saved as confusion_matrix.png")
plt.show()


# ---------------------------------------------------------------
# 7. Predict the sentiment of a new review
# ---------------------------------------------------------------
def predict_sentiment(text):
    vec = vectorizer.transform([clean_text(text)])
    pred = lr_model.predict(vec)[0]
    confidence = lr_model.predict_proba(vec)[0][pred]
    return ("Positive" if pred == 1 else "Negative"), round(confidence * 100, 2)


print("\n--- Sample predictions ---")
samples = [
    "The movie was excellent and interesting.",
    "The movie was boring and a complete waste of time.",
    "Great acting and a wonderful story!",
    "I did not like this film at all.",
]
for sample in samples:
    label, conf = predict_sentiment(sample)
    print(f"Review   : {sample}")
    print(f"Predicted: {label} ({conf}% confidence)\n")

# ---------------------------------------------------------------
# 8. Try your own review (type 'exit' to stop)
# ---------------------------------------------------------------
print("--- Try your own review ---")
while True:
    user_review = input("Enter a movie review (or 'exit'): ").strip()
    if user_review.lower() == "exit":
        print("Bye!")
        break
    if not user_review:
        continue
    label, conf = predict_sentiment(user_review)
    print(f"Predicted Sentiment: {label} ({conf}% confidence)\n")
