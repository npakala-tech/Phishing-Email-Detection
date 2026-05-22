
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import seaborn as sns
import matplotlib.pyplot as plt

# ==============================
# LOAD DATASET
# ==============================

data = pd.read_csv("emails.csv")

# Features and Labels
X = data["text"]
y = data["label"]

# ==============================
# TEXT TO NUMERICAL FEATURES
# ==============================

vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# ==============================
# SPLIT DATASET
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.25,
    random_state=42
)

# ==============================
# TRAIN MODEL
# ==============================

model = MultinomialNB()

model.fit(X_train, y_train)

# ==============================
# TEST MODEL
# ==============================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n===================================")
print(" PHISHING EMAIL DETECTION MODEL ")
print("===================================")

print(f"\nAccuracy: {accuracy * 100:.2f}%")

# ==============================
# CLASSIFICATION REPORT
# ==============================

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# ==============================
# CONFUSION MATRIX
# ==============================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n")

print(cm)

# ==============================
# PLOT CONFUSION MATRIX
# ==============================

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=["Phishing", "Safe"],
    yticklabels=["Phishing", "Safe"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Phishing Email Detection Confusion Matrix")

plt.show()

# ==============================
# URL DETECTION FUNCTION
# ==============================

def contains_url(text):

    url_pattern = r'https?://\S+|www\.\S+'

    return bool(re.search(url_pattern, text))

# ==============================
# PHISHING KEYWORDS
# ==============================

phishing_keywords = [
    "urgent",
    "verify",
    "bank",
    "password",
    "click",
    "login",
    "free",
    "winner",
    "lottery",
    "account",
    "suspended",
    "bitcoin",
    "security",
    "update",
    "confirm",
    "limited offer"
]

# ==============================
# REAL-TIME EMAIL TESTING
# ==============================

while True:

    email = input("\nEnter email text (type 'exit' to quit): ")

    # Exit Program
    if email.lower() == "exit":

        print("\nProgram Closed")

        break

    # Check URL
    if contains_url(email):

        print("⚠ Suspicious URL Detected!")

    # Convert to lowercase
    email_lower = email.lower()

    # Keyword Detection
    keyword_detected = any(
        word in email_lower for word in phishing_keywords
    )

    # Transform input
    email_vector = vectorizer.transform([email])

    # ML Prediction
    prediction = model.predict(email_vector)[0]

    # Final Prediction Logic
    if contains_url(email) and keyword_detected:

        final_prediction = "phishing"

    elif keyword_detected:

        final_prediction = "phishing"

    else:

        final_prediction = prediction

    # ==============================
    # OUTPUT RESULT
    # ==============================

    print(f"\nPrediction: {final_prediction.upper()}")

    if final_prediction == "phishing":

        print("⚠ Warning: This email may be dangerous!")

    else:

        print("✓ This email appears safe.")