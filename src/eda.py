import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/labeled_data.csv")

# Class names
class_names = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

df["class_name"] = df["class"].map(class_names)

# Display class distribution
print("\nCLASS DISTRIBUTION")
print(df["class_name"].value_counts())

# Calculate tweet lengths
df["tweet_length"] = df["tweet"].astype(str).apply(len)

print("\nTWEET LENGTH STATISTICS")
print(df["tweet_length"].describe())

# Plot class distribution
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="class_name",
    order=["Hate Speech", "Offensive Language", "Neither"]
)

plt.title("Hate Speech Dataset - Class Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("reports/class_distribution.png")
plt.show()

# Plot tweet length distribution
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tweet_length",
    hue="class_name",
    bins=40,
    element="step"
)

plt.title("Tweet Length Distribution")
plt.xlabel("Tweet Length (Characters)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("reports/tweet_length_distribution.png")
plt.show()

print("\nEDA completed successfully!")