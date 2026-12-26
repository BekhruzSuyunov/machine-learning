import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ==========================================
# PART 1: Data Loading, Splitting & Scaling
# ==========================================
# 1. Load the binary classification dataset
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Split into Train and Test sets (80% train, 20% test, stratified for class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Apply scaling
# Tree-based models (AdaBoost, Gradient Boosting, Decision Trees) are scale-invariant.
# However, KNN and Logistic Regression in Stacking strictly require feature scaling.
# Crucially, fit the scaler ONLY on X_train to prevent data leakage into X_test.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# PART 2: AdaBoost (Boosting)
# ==========================================
print("--- AdaBoost Results ---")
ada = AdaBoostClassifier(n_estimators=50, learning_rate=0.1, random_state=42)
ada.fit(X_train, y_train)

# Predictions on train and test sets
y_train_pred_ada = ada.predict(X_train)
y_test_pred_ada = ada.predict(X_test)

# Record Accuracy and F1-score
ada_results = pd.DataFrame({
    "Dataset": ["Train Set", "Test Set"],
    "Accuracy": [
        accuracy_score(y_train, y_train_pred_ada),
        accuracy_score(y_test, y_test_pred_ada)
    ],
    "F1-Score": [
        f1_score(y_train, y_train_pred_ada),
        f1_score(y_test, y_test_pred_ada)
    ]
})
print(ada_results.to_string(index=False))
print("\n")


# ==========================================
# PART 3: Gradient Boosting
# ==========================================
print("--- Gradient Boosting Experiments ---")
experiments = [
    {"n_estimators": 50,  "learning_rate": 0.05},
    {"n_estimators": 100, "learning_rate": 0.1},
    {"n_estimators": 200, "learning_rate": 0.2}
]

gb_records = []
for i, params in enumerate(experiments, 1):
    gb = GradientBoostingClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        random_state=42
    )
    gb.fit(X_train, y_train)
    
    train_pred = gb.predict(X_train)
    test_pred = gb.predict(X_test)
    
    gb_records.append({
        "Experiment": f"Exp {i}",
        "n_estimators": params["n_estimators"],
        "learning_rate": params["learning_rate"],
        "Train Accuracy": round(accuracy_score(y_train, train_pred), 4),
        "Test Accuracy": round(accuracy_score(y_test, test_pred), 4),
        "Test F1-Score": round(f1_score(y_test, test_pred), 4)
    })

gb_df = pd.DataFrame(gb_records)
print(gb_df.to_string(index=False))
print("\n")


# ==========================================
# PART 4: Stacking Using sklearn
# ==========================================
print("--- Stacking Classifier Results ---")
# 1 & 2. Define Base Models
base_models = [
    ('lr', LogisticRegression(max_iter=1000, random_state=42)),
    ('dt', DecisionTreeClassifier(max_depth=5, random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5))
]

# 3. Define Meta-learner
meta_learner = LogisticRegression(random_state=42)

# Build StackingClassifier (uses 5-fold cross-validation internally by default)
stacking_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_learner,
    cv=5
)

# Train on SCALED data because Logistic Regression and KNN are