import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans

# ---------------------------------------------------------
# Step 1 & 2: Load and Standardize Dataset
# ---------------------------------------------------------
# make_moons generates two interleaving half-circles
X, y_true = make_moons(n_samples=300, noise=0.07, random_state=42)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------
# Step 3 & 4: Initial DBSCAN Fit & Print Metrics
# ---------------------------------------------------------
print("--- Initial DBSCAN Configuration ---")
dbscan_init = DBSCAN(eps=0.3, min_samples=5)
dbscan_init.fit(X_scaled)

labels = dbscan_init.labels_
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

print(f"Cluster labels for first 30 samples:\n{labels[:30]}")
print(f"Number of clusters: {n_clusters}")
print(f"Number of noise points: {n_noise}\n")

# ---------------------------------------------------------
# Hyperparameter Tuning & Visualization
# ---------------------------------------------------------
# Define different combinations of (eps, min_samples)
configs = [
    (0.1, 5),   # Too strict (small eps)
    (0.3, 5),   # Balanced
    (0.3, 15),  # Too strict (high min_samples)
    (0.8, 5)    # Too loose (large eps)
]

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle("DBSCAN Hyperparameter Tuning on make_moons", fontsize=16)

for ax, (eps, min_s) in zip(axes, configs):
    db = DBSCAN(eps=eps, min_samples=min_s).fit(X_scaled)
    core_samples_mask = np.zeros_like(db.labels_, dtype=bool)
    core_samples_mask[db.core_sample_indices_] = True
    
    unique_labels = set(db.labels_)
    n_cl = len(unique_labels) - (1 if -1 in db.labels_ else 0)
    n_ns = list(db.labels_).count(-1)
    
    # Generate colors: Black for noise (-1)
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]
    for k, col in zip(unique_labels, colors):
        if k == -1:
            col = [0, 0, 0, 1] # Black for noise
            
        class_member_mask = (db.labels_ == k)
        xy = X_scaled[class_member_mask]
        
        # Plot points
        ax.scatter(xy[:, 0], xy[:, 1], c=[col], edgecolor='k', s=50)
        
    ax.set_title(f"eps={eps}, min_pts={min_s}\nClusters: {n_cl}, Noise: {n_ns}")
    ax.set_xticks(())
    ax.set_yticks(())

plt.show()

# ---------------------------------------------------------
# K-Means Comparison Visualization
# ---------------------------------------------------------
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(6, 5))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap='viridis', edgecolor='k')
plt.title("K-Means Failure on Non-Spherical Data")
plt.xticks(())
plt.yticks(())
plt.show()