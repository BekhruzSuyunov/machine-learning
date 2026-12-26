import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

class KMeans:
    def __init__(self, n_clusters, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        
        # Attributes to be set during fit
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None

    def fit(self, X):
        if self.random_state is not None:
            np.random.seed(self.random_state)
            
        # 1. Initialize centroids randomly from the data points
        random_idx = np.random.permutation(X.shape[0])[:self.n_clusters]
        self.cluster_centers_ = X[random_idx].copy()
        
        for i in range(self.max_iter):
            self.n_iter_ = i + 1
            
            # 2. Assign clusters: calculate distances from points to centroids
            # X shape: (N, D), centers shape: (K, D) -> diff shape: (N, K, D)
            distances = np.linalg.norm(X[:, np.newaxis] - self.cluster_centers_, axis=2)
            self.labels_ = np.argmin(distances, axis=1)
            
            # 3. Update centroids: calculate mean of points in each cluster
            new_centers = np.zeros_like(self.cluster_centers_)
            for k in range(self.n_clusters):
                cluster_points = X[self.labels_ == k]
                if len(cluster_points) > 0:
                    new_centers[k] = cluster_points.mean(axis=0)
                else:
                    # Handle empty clusters by keeping the previous centroid
                    new_centers[k] = self.cluster_centers_[k]
                    
            # 4. Check for convergence
            center_shift = np.linalg.norm(self.cluster_centers_ - new_centers)
            self.cluster_centers_ = new_centers
            
            if center_shift < self.tol:
                break
                
        # 5. Calculate inertia (sum of squared distances to closest centroid)
        distances = np.linalg.norm(X[:, np.newaxis] - self.cluster_centers_, axis=2)
        min_distances = np.min(distances, axis=1)
        self.inertia_ = np.sum(min_distances ** 2)
        
        return self
    
    def predict(self, X):
        distances = np.linalg.norm(X[:, np.newaxis] - self.cluster_centers_, axis=2)
        return np.argmin(distances, axis=1)
    
    def fit_predict(self, X):
        self.fit(X)
        return self.labels_


# ==========================================
# Execution and Visualization
# ==========================================
if __name__ == "__main__":
    # 1. Load dataset (make_blobs)
    X, y = make_blobs(n_samples=300, n_features=2, centers=3, random_state=42, cluster_std=1.5)

    # 2. Fit the custom KMeans
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(X)

    # 3. Print required attributes
    print("Cluster Centers:\n", kmeans.cluster_centers_)
    print("Inertia:", kmeans.inertia_)
    print("Number of Iterations:", kmeans.n_iter_)

    # 4. Visualization (2D)
    plt.figure(figsize=(8, 6))
    
    # Scatter plot of data points colored by cluster assignments
    plt.scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap='viridis', marker='o', alpha=0.6, label='Data Points')
    
    # Highlight the centroids
    plt.scatter(
        kmeans.cluster_centers_[:, 0], 
        kmeans.cluster_centers_[:, 1], 
        c='red', 
        s=200, 
        marker='X', 
        edgecolor='black', 
        label='Centroids'
    )
    
    plt.title('Custom KMeans Clustering')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()
