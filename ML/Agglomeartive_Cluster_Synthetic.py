import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.datasets import make_blobs 
from sklearn.cluster import AgglomerativeClustering 
# Step 1: Generate synthetic dataset 
X, y_true = make_blobs(n_samples=200, centers=4, cluster_std=1.0, 
random_state=42) 
# Step 2: Apply Agglomerative Clustering 
agg_clust = AgglomerativeClustering(n_clusters=4, linkage='ward') 
y_pred = agg_clust.fit_predict(X) 
# Step 3: Plot the clusters 
plt.figure(figsize=(8,6)) 
plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='rainbow', s=50) 
plt.title("Agglomerative Clustering on Synthetic Dataset") 
plt.xlabel("Feature 1") 
plt.ylabel("Feature 2") 
plt.show()