import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
        
    def fit(self, X):
        # 1. Center the data using the mean
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # 2. Compute the covariance matrix
        # rowvar=False because rows are samples and columns are features
        cov_matrix = np.cov(X_centered, rowvar=False)
        
        # 3. Compute eigenvalues and eigenvectors
        # eigh is optimized and numerically stable for symmetric matrices (like covariance)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # 4. Sort components by descending eigenvalues
        # eigh returns ascending order, so we reverse the sort
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        
        # 5. Select top n_components
        self.explained_variance_ = eigenvalues[:self.n_components]
        # Transpose to match sklearn's shape: (n_components, n_features)
        self.components_ = eigenvectors[:, :self.n_components].T 
        
        # Compute explained variance ratio
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        
        return self
        
    def transform(self, X):
        # 6. Project data correctly
        X_centered = X - self.mean_
        return np.dot(X_centered, self.components_.T)
        
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

if __name__ == "__main__":
    # 1. Load dataset (Breast Cancer)
    data = load_breast_cancer()
    X = data.data
    
    # 2. Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Fit custom PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # 4. Print required attributes
    print("components_.shape:", pca.components_.shape)
    print("explained_variance_ratio_:", pca.explained_variance_ratio_)