# ==============================
# Step 5: Evaluate Clustering - Silhouette Score
# ==============================

import pandas as pd
from sklearn.metrics import silhouette_score

# Load dataset with cluster labels
df = pd.read_csv("Mall_Customers_Clustered.csv")

# Features used for clustering
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

# Cluster labels
labels = df['Cluster']

# ========================
# Calculate Silhouette Score
# ========================
score = silhouette_score(X, labels)
print(f"Silhouette Score: {score:.3f}")

if score > 0.5:
    print("✅ Good clustering structure")
elif score > 0.25:
    print("⚠ Clusters are reasonable but could be improved")
else:
    print("❌ Poor clustering structure - consider re-evaluating K or features")
