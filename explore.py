
import pandas as pd

# Load the dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Display first five rows
print("\nFirst five rows:")
print(df.head())

# Dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Column names
print("\nColumns:")
print(df.columns.tolist())

# Fraud distribution
print("\nClass distribution:")
print(df["Class"].value_counts())

# Missing values
print("\nMissing values:")
print(df.isnull().sum().sum())


print("\nTime information:")
print("Minimum time:", df["Time"].min())
print("Maximum time:", df["Time"].max())

print("\nIs dataset chronologically sorted?")
print(df["Time"].is_monotonic_increasing)

print("\nFraud distribution over time:")
split_index = int(len(df) * 0.8)

print("Training period:")
print(df.iloc[:split_index]["Class"].value_counts())

print("\nTesting period:")
print(df.iloc[split_index:]["Class"].value_counts())
