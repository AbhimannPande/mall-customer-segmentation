# preprocessing_mall_customers_full_screenshots.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
import numpy as np
import os

# Create screenshots folder
os.makedirs("Screenshots", exist_ok=True)

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

# =======================
#  BEFORE PREPROCESSING
# =======================

# Missing values heatmap
plt.figure(figsize=(6, 3))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values - Before Preprocessing")
plt.savefig("Screenshots/missing_before.png")
plt.close()

# Gender distribution
if "Gender" in df.columns:
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x="Gender", hue="Gender", legend=False, palette="pastel")
    plt.title("Gender Distribution - Before")
    plt.savefig("Screenshots/gender_before.png")
    plt.close()

# Histograms for numeric features
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    plt.figure(figsize=(5, 4))
    sns.histplot(df[col], kde=True, color="skyblue")
    plt.title(f"{col} Distribution - Before")
    plt.savefig(f"Screenshots/{col}_hist_before.png")
    plt.close()

# Boxplots for numeric features
for col in numeric_cols:
    plt.figure(figsize=(5, 4))
    sns.boxplot(y=df[col], color="lightgreen")
    plt.title(f"{col} Boxplot - Before")
    plt.savefig(f"Screenshots/{col}_box_before.png")
    plt.close()

# Correlation heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap - Before")
plt.savefig("Screenshots/corr_before.png")
plt.close()

# =======================
# ANOMALY CHECKS
# =======================
print("\n===== ANOMALY CHECK =====")
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())
print("\nData Types:\n", df.dtypes)

# Invalid category check
if "Gender" in df.columns:
    print("\nInvalid Gender Values:", set(df["Gender"]) - {"Male", "Female"})

# Negative value check
for col in numeric_cols:
    if (df[col] < 0).any():
        print(f"{col} has negative values!")

# Outlier detection
Q1 = df[numeric_cols].quantile(0.25)
Q3 = df[numeric_cols].quantile(0.75)
IQR = Q3 - Q1
outlier_counts = ((df[numeric_cols] < (Q1 - 1.5 * IQR)) | (df[numeric_cols] > (Q3 + 1.5 * IQR))).sum()
print("\nOutlier Counts (IQR):\n", outlier_counts)

# =======================
# PREPROCESSING
# =======================
df.drop(columns=['CustomerID'], inplace=True)

# Encode Gender
if "Gender" in df.columns:
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])

# Remove outliers
for col in numeric_cols:
    if col in df.columns:
        Q1_col = df[col].quantile(0.25)
        Q3_col = df[col].quantile(0.75)
        IQR_col = Q3_col - Q1_col
        lower = Q1_col - 1.5 * IQR_col
        upper = Q3_col + 1.5 * IQR_col
        df = df[(df[col] >= lower) & (df[col] <= upper)]

# Scale numeric features
scaler = StandardScaler()
scaled_cols = df.select_dtypes(include=[np.number]).columns
df[scaled_cols] = scaler.fit_transform(df[scaled_cols])

# =======================
#  AFTER PREPROCESSING
# =======================

# Missing values heatmap
plt.figure(figsize=(6, 3))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values - After Preprocessing")
plt.savefig("Screenshots/missing_after.png")
plt.close()

# Histograms for numeric features
for col in scaled_cols:
    plt.figure(figsize=(5, 4))
    sns.histplot(df[col], kde=True, color="orange")
    plt.title(f"{col} Distribution - After")
    plt.savefig(f"Screenshots/{col}_hist_after.png")
    plt.close()

# Boxplots for numeric features
for col in scaled_cols:
    plt.figure(figsize=(5, 4))
    sns.boxplot(y=df[col], color="salmon")
    plt.title(f"{col} Boxplot - After")
    plt.savefig(f"Screenshots/{col}_box_after.png")
    plt.close()

# Correlation heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(df[scaled_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap - After")
plt.savefig("Screenshots/corr_after.png")
plt.close()

# Save processed dataset
df.to_csv("Mall_Customers_Processed.csv", index=False)

print("\n===== PREPROCESSING COMPLETE =====")
print("Processed dataset saved as 'Mall_Customers_Processed.csv'")
print("All screenshots saved in 'Screenshots/' folder")
