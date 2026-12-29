import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("dataset/processed_tweets.csv")

X = df["cleaned_tweet"].fillna("")
y = df["class"]

# Same split for all models
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

results = []

for name, classifier in models.items():

    print(f"\n{'=' * 50}")
    print(f"Training: {name}")
    print("=" * 50)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=[
            "Hate Speech",
            "Offensive Language",
            "Neither"
        ],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Macro Precision": precision_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Macro F1": f1_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Weighted F1": f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        )
    })

# Create comparison table
comparison = pd.DataFrame(results)
comparison = comparison.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# Save results
comparison.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nComparison saved to reports/model_comparison.csv")