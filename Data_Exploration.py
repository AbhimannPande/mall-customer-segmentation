# data_exploration.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("Mall_Customers.csv")

# 2. Basic info
print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- First 5 Rows ---")
print(df.head())

# 3. Statistical summary
print("\n--- Statistical Summary ---")
print(df.describe())

# 4. Unique values for each column
print("\n--- Unique Values ---")
for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")

# 5. Gender distribution
plt.figure(figsize=(5,4))
sns.countplot(data=df, x="Gender", palette="pastel")
plt.title("Gender Distribution")
plt.show()

# 6. Age distribution
plt.figure(figsize=(6,4))
sns.histplot(df['Age'], bins=15, kde=True, color="skyblue")
plt.title("Age Distribution")
plt.show()

# 7. Annual Income distribution
plt.figure(figsize=(6,4))
sns.histplot(df['Annual Income (k$)'], bins=15, kde=True, color="orange")
plt.title("Annual Income Distribution")
plt.show()

# 8. Spending Score distribution
plt.figure(figsize=(6,4))
sns.histplot(df['Spending Score (1-100)'], bins=15, kde=True, color="green")
plt.title("Spending Score Distribution")
plt.show()

# 9. Pairplot for numeric features
sns.pairplot(df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']], diag_kind='kde')
plt.suptitle("Pairplot of Numeric Features", y=1.02)
plt.show()

# 10. Correlation heatmap
plt.figure(figsize=(6,4))
sns.heatmap(df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
