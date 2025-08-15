# ==============================
# Step 4: Cluster Visualization
# ==============================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import os

# Create folder for screenshots
os.makedirs("Screenshots/Cluster_Visualization", exist_ok=True)

# Load dataset with cluster labels
df = pd.read_csv("Mall_Customers_Clustered.csv")

# Features used for clustering
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

# ========================
# 1. PCA for 2D visualization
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
plt.title('K-Means Clusters (PCA View)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend(title='Cluster')
plt.grid(True)
plt.savefig("Screenshots/Cluster_Visualization/clusters_pca.png", dpi=300, bbox_inches='tight')
plt.show()

# ========================
# 2. Scatter plot using two raw features
# ========================
plt.figure(figsize=(7,5))
sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='viridis',
    data=df,
    s=80
)
plt.title('Clusters: Income vs Spending Score')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend(title='Cluster')
plt.grid(True)
plt.savefig("Screenshots/Cluster_Visualization/clusters_income_spending.png", dpi=300, bbox_inches='tight')
plt.show()

print("✅ Step 4 complete! Cluster plots saved in 'Screenshots/Cluster_Visualization/'")
