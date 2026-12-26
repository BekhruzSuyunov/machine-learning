import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA

def main():
    print("=== Step 1 & 2: Load Dataset and Exploration ===")
    # Core Concept (Support Vector Machine): A supervised machine learning algorithm that classifies data by finding the optimal hyperplane that maximizes the margin between different classes.
    
    digits = load_digits()
    X, y = digits.data, digits.target
    
    print(f"Dataset Shape: {X.shape[0]} samples, {X.shape[1]} features (8x8 images flattened)")
    
    # Class distribution
    class_counts = np.bincount(y)
    print("Target Class Distribution (0-9):")
    for i, count in enumerate(class_counts):
        print(f"Digit {i}: {count} samples")
        
    # Plot a few example digits
    fig, axes = plt.subplots(1, 5, figsize=(10, 3))
    for i, ax in enumerate(axes):
        ax.imshow(X[i].reshape(8, 8), cmap='gray')
        ax.set_title(f"Label: {y[i]}")
        ax.axis('off')
    plt.suptitle("Sample Digits from the Dataset")
    plt.tight_layout()
    plt.show()

    print("\n=== Step 3: Data Splitting ===")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Data split into 80% train and 20% test sets, and scaled using StandardScaler.")

    print("\n=== Step 4: Build a Linear SVM Classifier ===")
    svm_linear = SVC(kernel='linear', random_state=42)
    svm_linear.fit(X_train_scaled, y_train)
    y_pred_linear = svm_linear.predict(X_test_scaled)
    
    print(f"Linear SVM Accuracy: {accuracy_score(y_test, y_pred_linear):.4f}")
    print("Classification Report (Linear):\n", classification_report(y_test, y_pred_linear))

    print("\n=== Step 5: Experiment with Kernels ===")
    kernels = ['poly', 'rbf']
    for k in kernels:
        svm_model = SVC(kernel=k, random_state=42)
        svm_model.fit(X_train_scaled, y_train)
        y_pred = svm_model.predict(X_test_scaled)
        print(f"Kernel: {k.upper()} | Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    print("\n=== Step 6: Hyperparameter Tuning ===")
    param_grid = [
        {'kernel': ['rbf'], 'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.1, 0.01, 0.001]},
        {'kernel': ['poly'], 'C': [0.1, 1, 10], 'degree': [2, 3, 4], 'gamma': ['scale', 'auto']}
    ]
    
    # verbose=2 as requested to track progress
    grid_search = GridSearchCV(SVC(random_state=42), param_grid, cv=3, verbose=2, n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    
    best_svm = grid_search.best_estimator_
    print("\nBest Hyperparameters found:", grid_search.best_params_)
    
    y_pred_best = best_svm.predict(X_test_scaled)
    best_accuracy = accuracy_score(y_test, y_pred_best)
    print(f"Best Model Accuracy: {best_accuracy:.4f}")

    print("\n=== Bonus: Comparison with Logistic Regression ===")
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train_scaled, y_train)
    y_pred_lr = log_reg.predict(X_test_scaled)
    print(f"Logistic Regression Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")

    print("\n=== Step 7: Visualization ===")
    # 1. Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f"Confusion Matrix (Best SVM: {grid_search.best_params_['kernel']})")
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

    # 2. PCA Dimensionality Reduction to 2D
    pca = PCA(n_components=2, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, cmap='tab10', alpha=0.7, s=15)
    plt.colorbar(scatter, ticks=range(10), label='Digit Class')
    plt.title('2D PCA Projection of the Digits Dataset')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.show()

if __name__ == "__main__":
    main()