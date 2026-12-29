import pandas as pd

# Load the dataset
file_path = "dataset/labeled_data.csv"
df = pd.read_csv(file_path)

# Display basic information
print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

print("\n========== CLASS DISTRIBUTION ==========")
print(df["class"].value_counts().sort_index())