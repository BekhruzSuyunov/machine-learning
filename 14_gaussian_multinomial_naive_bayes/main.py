import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# Core Concept Reminder:
# - Gaussian NB: Assumes features follow a normal distribution. Built for continuous data.
# - Multinomial NB: Assumes features follow a multinomial distribution. Built for discrete counts (e.g., word frequencies).
# ==========================================

print("--- Task 1: Gaussian Naive Bayes (Iris Dataset) ---")

# Step 1: Load the Iris dataset
iris = load_iris()
X_iris = iris.data
y_iris = iris.target

# Step 2: Split the data into training and test sets (70/30 split)
X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=42
)

# Step 3: Initialize a GaussianNB model
gnb = GaussianNB()

# Step 4: Train the model and evaluate performance
gnb.fit(X_train_iris, y_train_iris)
y_pred_iris = gnb.predict(X_test_iris)

print(f"Accuracy: {accuracy_score(y_test_iris, y_pred_iris):.4f}")
print("\nClassification Report:")
print(classification_report(y_test_iris, y_pred_iris, target_names=iris.target_names))


# ==========================================
# Task 2: Multinomial Naive Bayes on Word Frequencies
# ==========================================
print("\n--- Task 2: Multinomial Naive Bayes (SMS Spam Dataset) ---")

# Step 1: Load the SMS Spam dataset
url = 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv'
df_spam = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

X_spam = df_spam['message']
y_spam = df_spam['label']

# Step 2: Extract word frequency features using CountVectorizer (binary=False by default)
vectorizer = CountVectorizer()
X_spam_vec = vectorizer.fit_transform(X_spam)

# Step 3: Split the data into training and test sets (70/30 split)
X_train_spam, X_test_spam, y_train_spam, y_test_spam = train_test_split(
    X_spam_vec, y_spam, test_size=0.3, random_state=42
)

# Step 4: Initialize and train a MultinomialNB model
mnb = MultinomialNB()
mnb.fit(X_train_spam, y_train_spam)

# Step 5: Evaluate the model
y_pred_spam = mnb.predict(X_test_spam)

print(f"Accuracy: {accuracy_score(y_test_spam, y_pred_spam):.4f}")
print("\nClassification Report:")
print(classification_report(y_test_spam, y_pred_spam))
