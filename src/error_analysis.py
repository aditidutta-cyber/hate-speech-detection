import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix

# Load dataset
df = pd.read_csv("dataset/processed_tweets.csv")

X = df["cleaned_tweet"].fillna("")
y = df["class"]

# Same test split used earlier
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Rebuild tuned Linear SVM
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )),
    ("classifier", LinearSVC(
        C=0.1,
        class_weight="balanced",
        random_state=42
    ))
])

# Train on training data only
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Find incorrectly classified examples
results = pd.DataFrame({
    "Tweet": X_test.values,
    "Actual": y_test.values,
    "Predicted": predictions
})

errors = results[
    results["Actual"] != results["Predicted"]
]

labels = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

print("\n========== ERROR ANALYSIS ==========")
print("Total incorrect predictions:", len(errors))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nFirst 15 misclassified examples:\n")

for _, row in errors.head(15).iterrows():
    print("Tweet:", row["Tweet"])
    print("Actual:", labels[row["Actual"]])
    print("Predicted:", labels[row["Predicted"]])
    print("-" * 60)

# Save all errors for further inspection
errors.to_csv("reports/misclassified_tweets.csv", index=False)

print("\nMisclassified examples saved to reports/misclassified_tweets.csv")