# ==============================
# Mall Customers: K-Means Pipeline
# Steps 2–5 in one script
# ==============================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os

# Create screenshots folder
os.makedirs("Screenshots", exist_ok=True)

# ========================
# 1. Load Processed Dataset
# ========================
df = pd.read_csv("Mall_Customers_Processed.csv")

# Select numeric features for clustering
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# ========================
# 2. Elbow Method to Find Optimal K
# ========================
inertia = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(7,5))
plt.plot(K_range, inertia, marker='o')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal K')
plt.grid(True)
plt.savefig("Screenshots/elbow_method.png", dpi=300, bbox_inches='tight')
plt.close()

# ========================
# 3. Fit K-Means with Chosen K
# ========================
# Replace 5 with the optimal K from elbow plot
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# ========================
# 4. PCA for 2D Cluster Visualization
# ========================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
df['PCA1'] = X_pca[:, 0]
df['PCA2'] = X_pca[:, 1]

plt.figure(figsize=(8,6))
sns.scatterplot(
    x='PCA1', y='PCA2',
    hue='Cluster',
    palette='viridis',
    data=df,
    s=100,
    alpha=0.8
)
plt.title(f'K-Means Clusters (PCA View) - K={optimal_k}')
plt.legend()
plt.savefig("Screenshots/clusters_pca.png", dpi=300, bbox_inches='tight')
plt.close()

# ========================
# 5. Evaluate Clustering with Silhouette Score
# ========================
score = silhouette_score(X, df['Cluster'])
print(f"Silhouette Score: {score:.3f}")

# ========================
# Save Clustered Dataset
# ========================
df.to_csv("Mall_Customers_Clustered.csv", index=False)

print("✅ K-Means clustering complete!")
print("Screenshots saved in 'Screenshots/' folder")
print("Clustered dataset saved as 'Mall_Customers_Clustered.csv'")
