"""
Pipeline vs Manual Preprocessing Baseline
-----------------------------------------
Dataset: Breast Cancer Wisconsin (sklearn built-in)
Task: Binary Classification (0 = Malignant, 1 = Benign)
"""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Set seed for reproducibility
SEED = 42

# ---------------------------------------------------------------------
# DATA LOADING & TRAIN-TEST SPLIT
# ---------------------------------------------------------------------
cancer = load_breast_cancer()
X, y = cancer.data, cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

# ---------------------------------------------------------------------
# STEP 1: BASELINE MODEL (MANUAL PREPROCESSING)
# ---------------------------------------------------------------------
# Fit scaler on training set and transform both train and test sets
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train baseline Logistic Regression
baseline_model = LogisticRegression(random_state=SEED)
baseline_model.fit(X_train_scaled, y_train)

# Evaluate
baseline_preds = baseline_model.predict(X_test_scaled)
baseline_acc = accuracy_score(y_test, baseline_preds)

print("=" * 55)
print("BASELINE EVALUATION (MANUAL PREPROCESSING)")
print("=" * 55)
print(f"Baseline Test Accuracy: {baseline_acc:.4f}\n")

# ---------------------------------------------------------------------
# STEP 2: FIRST PIPELINE (PREPROCESSING + MODEL)
# ---------------------------------------------------------------------
# Create pipeline combining StandardScaler and LogisticRegression
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(random_state=SEED))
])

# Fit pipeline on training data (automatically scales train data and fits model)
pipeline.fit(X_train, y_train)

# Evaluate on test data (automatically applies fitted scale to test data before predicting)
pipeline_preds = pipeline.predict(X_test)
pipeline_acc = accuracy_score(y_test, pipeline_preds)

print("=" * 55)
print("PIPELINE EVALUATION")
print("=" * 55)
print(f"Pipeline Test Accuracy: {pipeline_acc:.4f}\n")
