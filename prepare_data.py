
import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Calculate the 80% split position
split_index = int(len(df) * 0.8)

# Split chronologically
train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

# Separate features (X) and target (y)
X_train = train_df.drop("Class", axis=1)
y_train = train_df["Class"]

X_test = test_df.drop("Class", axis=1)
y_test = test_df["Class"]

# Display dataset sizes
print("Training features:", X_train.shape)
print("Training target:", y_train.shape)

print("Testing features:", X_test.shape)
print("Testing target:", y_test.shape)

# Display fraud counts
print("\nTraining fraud cases:", y_train.sum())
print("Testing fraud cases:", y_test.sum())
