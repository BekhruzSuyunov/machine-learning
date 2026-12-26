import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score

def main():
    print("========================================")
    print("1. DATA LOADING & BASELINE MODEL")
    print("========================================")
    
    # Load dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    print(f"Dataset Shape: {X.shape}")
    print(f"Number of Features: {X.shape[1]}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Logistic Regression on original data
    start_time = time.time()
    log_reg_orig = LogisticRegression(max_iter=10000)
    log_reg_orig.fit(X_train, y_train)
    orig_train_time = time.time() - start_time

    orig_pred = log_reg_orig.predict(X_test)
    orig_acc = accuracy_score(y_test, orig_pred)

    print(f"Original Data - Accuracy: {orig_acc:.4f}")
    print(f"Original Data - Training Time: {orig_train_time:.5f} seconds\n")

    print("========================================")
    print("2. FEATURE SCALING")
    print("========================================")
    
    # Apply StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression on scaled data
    start_time = time.time()
    log_reg_scaled = LogisticRegression(max_iter=10000)
    log_reg_scaled.fit(X_train_scaled, y_train)
    scaled_train_time = time.time() - start_time

    scaled_pred = log_reg_scaled.predict(X_test_scaled)
    scaled_acc = accuracy_score(y_test, scaled_pred)

    print(f"Scaled Data - Accuracy: {scaled_acc:.4f}")
    print(f"Scaled Data - Training Time: {scaled_train_time:.5f} seconds")
    print(f"Improvement: Accuracy changed by {(scaled_acc - orig_acc):.4f}, Time changed by {(scaled_train_time - orig_train_time):.5f} seconds\n")
    
    print("--- MARKDOWN ANSWER: Why PCA requires standardized features ---")
    print("PCA identifies directions that maximize variance. If features are not standardized,")
    print("variables with larger scales (e.g., thousands vs decimals) will mathematically")
    print("dominate the variance calculations. Standardizing ensures every feature contributes equally.\n")

    print("========================================")
    print("3. PCA USING SKLEARN (Close plot to continue)")
    print("========================================")
    
    # Apply PCA(n_components=2)
    pca_2 = PCA(n_components=2)
    X_pca_2 = pca_2.fit_transform(X_train_scaled)

    # Plot Original vs PCA
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.scatter(X_train_scaled[:, 0], X_train_scaled[:, 1], c=y_train, cmap='viridis', alpha=0.7)
    ax1.set_title("Original Features (Feature 0 vs 1)")
    ax1.set_xlabel("Mean Radius (Scaled)")
    ax1.set_ylabel("Mean Texture (Scaled)")

    ax2.scatter(X_pca_2[:, 0], X_pca_2[:, 1], c=y_train, cmap='viridis', alpha=0.7)
    ax2.set_title("PCA: First 2 Principal Components")
    ax2.set_xlabel("Principal Component 1")
    ax2.set_ylabel("Principal Component 2")
    
    plt.show()

    print("========================================")
    print("4. EXPLAINED VARIANCE ANALYSIS (Close plot to continue)")
    print("========================================")
    
    # Fit PCA with all components
    pca_all = PCA(n_components=None)
    pca_all.fit(X_train_scaled)

    # Calculate variance
    exp_variance = pca_all.explained_variance_ratio_
    cum_variance = np.cumsum(exp_variance)

    # Determine components for 90% variance
    n_components_90 = np.argmax(cum_variance >= 0.90) + 1
    print(f"Number of components needed for 90% variance: {n_components_90}\n")

    print("--- MARKDOWN ANSWER: How explained variance guides component selection ---")
    print("Explained variance quantifies how much of the dataset's total information is")
    print("captured by each component. By analyzing cumulative variance, you can pinpoint")
    print("the threshold where dropping remaining components results in negligible information loss.\n")

    # Plot variance
    plt.figure(figsize=(10, 5))
    plt.bar(range(1, len(exp_variance) + 1), exp_variance, alpha=0.5, align='center', label='Individual explained variance')
    plt.step(range(1, len(cum_variance) + 1), cum_variance, where='mid', label='Cumulative explained variance')
    plt.axhline(y=0.90, color='r', linestyle='--', label='90% Threshold')
    plt.axvline(x=n_components_90, color='g', linestyle='--', label=f'{n_components_90} Components')
    plt.ylabel('Explained variance ratio')
    plt.xlabel('Principal component index')
    plt.legend(loc='best')
    plt.title('Explained Variance Analysis')
    plt.show()

    print("========================================")
    print("5. DIMENSIONALITY REDUCTION FOR MODELING")
    print("========================================")
    
    # Reduce data to components covering ~90% variance
    pca_90 = PCA(n_components=n_components_90)
    X_train_pca = pca_90.fit_transform(X_train_scaled)
    X_test_pca = pca_90.transform(X_test_scaled)

    # Train Logistic Regression
    start_time = time.time()
    log_reg_pca = LogisticRegression(max_iter=10000)
    log_reg_pca.fit(X_train_pca, y_train)
    pca_train_time = time.time() - start_time

    pca_pred = log_reg_pca.predict(X_test_pca)
    pca_acc = accuracy_score(y_test, pca_pred)

    print(f"Original (Scaled) - Features: {X_train_scaled.shape[1]}, Accuracy: {scaled_acc:.4f}, Time: {scaled_train_time:.5f}s")
    print(f"PCA (90% Variance) - Features: {n_components_90}, Accuracy: {pca_acc:.4f}, Time: {pca_train_time:.5f}s\n")

    print("--- MARKDOWN ANSWER: Explain trade-offs between accuracy and efficiency ---")
    print("Dropping dimensions increases efficiency (faster training, lower memory usage)")
    print("but trades off accuracy, as some data variance is inevitably discarded. However,")
    print("it can occasionally improve accuracy by removing noise (preventing overfitting).\n")

    print("========================================")
    print("6. VISUALIZATION WITH t-SNE (Close plot to finish)")
    print("========================================")
    
    # Apply t-SNE
    print("Computing t-SNE (this may take a moment)...")
    tsne = TSNE(n_components=2, random_state=42)
    X_tsne = tsne.fit_transform(X_train_scaled)

    # Plot PCA vs t-SNE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.scatter(X_pca_2[:, 0], X_pca_2[:, 1], c=y_train, cmap='viridis', alpha=0.7)
    ax1.set_title("PCA (Linear)")
    ax1.set_xlabel("PC 1")
    ax1.set_ylabel("PC 2")

    ax2.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_train, cmap='viridis', alpha=0.7)
    ax2.set_title("t-SNE (Non-Linear)")
    ax2.set_xlabel("t-SNE Dimension 1")
    ax2.set_ylabel("t-SNE Dimension 2")

    plt.show()
    print("Execution complete.")

if __name__ == "__main__":
    main()