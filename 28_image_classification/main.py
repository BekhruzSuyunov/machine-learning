import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import time

# ==========================================
# 1. Load Data and Explore Structure
# ==========================================
print("Fetching CIFAR-10 dataset (this may take a minute)...")
# fetch_openml allows us to get CIFAR-10 without deep learning frameworks
cifar = fetch_openml('CIFAR_10', version=1, as_frame=False, parser='auto')

X = cifar.data
y = cifar.target.astype(int)

print(f"Total samples: {X.shape[0]}")
print(f"Features per sample: {X.shape[1]} (which is 32x32 pixels * 3 RGB channels)")
print(f"Number of classes: {len(np.unique(y))}")

# ==========================================
# 2. Data Preprocessing
# ==========================================
# Scikit-learn requires 2D arrays (n_samples, n_features). The data is already 
# flat (60000, 3072). We demonstrate reshaping to image dimensions for visualization, 
# then ensure it is flat for the ML models.
X_images = X.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1) # Reshape to (Samples, H, W, Channels)

# Scale features from [0, 255] to [0, 1]
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split into training and testing sets (standard 50k/10k split for CIFAR-10)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=10000, random_state=42, stratify=y)

# DESIGN CHOICE: Dimensionality Reduction via PCA
# 3072 features is computationally expensive for tree-based ensembles. 
# We apply PCA to retain 80% of the variance, drastically reducing feature count while maintaining core info.
pca = PCA(n_components=0.80, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print(f"Features reduced from {X_train.shape[1]} to {X_train_pca.shape[1]} using PCA.")

# ==========================================
# 3. Baseline Model (Logistic Regression)
# ==========================================
print("\nTraining Baseline Model (Logistic Regression)...")
start_time = time.time()
baseline_model = LogisticRegression(max_iter=1000, random_state=42)
baseline_model.fit(X_train_pca, y_train)
baseline_preds = baseline_model.predict(X_test_pca)
print(f"Baseline training time: {time.time() - start_time:.2f} seconds")

# ==========================================
# 4. Ensemble Model (Random Forest)
# ==========================================
print("\nTraining Ensemble Model (Random Forest)...")
start_time = time.time()
# Using 150 trees and limiting depth slightly to prevent severe overfitting on pixel data
ensemble_model = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42, n_jobs=-1)
ensemble_model.fit(X_train_pca, y_train)
ensemble_preds = ensemble_model.predict(X_test_pca)
print(f"Ensemble training time: {time.time() - start_time:.2f} seconds")

# ==========================================
# 5 & 6. Evaluate and Report Metrics
# ==========================================
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

print("\n--- Baseline Model Performance (Logistic Regression) ---")
print(f"Accuracy: {accuracy_score(y_test, baseline_preds):.4f}")

print("\n--- Ensemble Model Performance (Random Forest) ---")
print(f"Accuracy: {accuracy_score(y_test, ensemble_preds):.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, ensemble_preds, target_names=classes))

# Confusion Matrix plotting
cm = confusion_matrix(y_test, ensemble_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
plt.title("Random Forest Confusion Matrix - CIFAR-10")
plt.tight_layout()
plt.show()