import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

digits = load_digits()
X, y = digits.data, digits.target

print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))
print("Unique class labels:", np.unique(y))
print("Min pixel:", np.min(X))
print("Max pixel:", np.max(X))

plt.matshow(digits.images[0], cmap='gray')
plt.title("Example Digit: Label 0")
plt.axis('off')
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=42))
log_reg.fit(X_train_scaled, y_train)

svc_model = SVC(kernel='rbf', probability=True, random_state=42)
svc_model.fit(X_train_scaled, y_train)

y_pred_log = log_reg.predict(X_test_scaled)
y_prob_log = log_reg.predict_proba(X_test_scaled)

y_pred_svc = svc_model.predict(X_test_scaled)
y_prob_svc = svc_model.predict_proba(X_test_scaled)

acc_log = accuracy_score(y_test, y_pred_log)
acc_svc = accuracy_score(y_test, y_pred_svc)

print(f"\nLogistic Regression Accuracy: {acc_log:.4f}")
print(f"SVM Accuracy:                {acc_svc:.4f}")

cm_log = confusion_matrix(y_test, y_pred_log)
cm_svc = confusion_matrix(y_test, y_pred_svc)

print("\n--- Logistic Regression Classification Report ---")
print(classification_report(y_test, y_pred_log))

print("\n--- Support Vector Machine Classification Report ---")
print(classification_report(y_test, y_pred_svc))

macro_prec_log = precision_score(y_test, y_pred_log, average='macro')
macro_rec_log = recall_score(y_test, y_pred_log, average='macro')
macro_f1_log = f1_score(y_test, y_pred_log, average='macro')

weighted_prec_log = precision_score(y_test, y_pred_log, average='weighted')
weighted_rec_log = recall_score(y_test, y_pred_log, average='weighted')
weighted_f1_log = f1_score(y_test, y_pred_log, average='weighted')

macro_prec_svc = precision_score(y_test, y_pred_svc, average='macro')
macro_rec_svc = recall_score(y_test, y_pred_svc, average='macro')
macro_f1_svc = f1_score(y_test, y_pred_svc, average='macro')

weighted_prec_svc = precision_score(y_test, y_pred_svc, average='weighted')
weighted_rec_svc = recall_score(y_test, y_pred_svc, average='weighted')
weighted_f1_svc = f1_score(y_test, y_pred_svc, average='weighted')

metrics_df = pd.DataFrame({
    'Metric': [
        'Macro Precision', 'Macro Recall', 'Macro F1',
        'Weighted Precision', 'Weighted Recall', 'Weighted F1'
    ],
    'Logistic Regression': [
        macro_prec_log, macro_rec_log, macro_f1_log,
        weighted_prec_log, weighted_rec_log, weighted_f1_log
    ],
    'SVM': [
        macro_prec_svc, macro_rec_svc, macro_f1_svc,
        weighted_prec_svc, weighted_rec_svc, weighted_f1_svc
    ]
})

print("\n--- Multiclass Averaged Metrics ---")
print(metrics_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.heatmap(cm_log, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=range(10), yticklabels=range(10))
axes[0].set_title('Logistic Regression Confusion Matrix')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

sns.heatmap(cm_svc, annot=True, fmt='d', cmap='Purples', ax=axes[1],
            xticklabels=range(10), yticklabels=range(10))
axes[1].set_title('SVM Confusion Matrix')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
plt.show()

lb = LabelBinarizer()
y_test_bin = lb.fit_transform(y_test)
n_classes = 10

plt.figure(figsize=(10, 7))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob_log[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {i} (AUC = {roc_auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Logistic Regression One-vs-Rest ROC Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 7))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob_svc[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {i} (AUC = {roc_auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('SVM One-vs-Rest ROC Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

np.random.seed(42)
sample_indices = np.random.choice(len(X_test), 10, replace=False)

fig, axes = plt.subplots(2, 5, figsize=(12, 6))
axes = axes.ravel()

for idx, ax_i in zip(sample_indices, axes):
    image = X_test[idx].reshape(8, 8)
    true_lbl = y_test[idx]
    pred_lbl = y_pred_svc[idx]

    ax_i.imshow(image, cmap='binary', interpolation='nearest')
    ax_i.set_title(f"True: {true_lbl}\nPred: {pred_lbl}", fontsize=10)
    ax_i.axis('off')

    color = 'green' if true_lbl == pred_lbl else 'red'
    for spine in ax_i.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(3)
        spine.set_visible(True)

plt.tight_layout()
plt.show()
