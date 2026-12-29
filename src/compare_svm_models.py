import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

# Load dataset
df = pd.read_csv("dataset/processed_tweets.csv")

X = df["cleaned_tweet"].fillna("")
y = df["class"]

# Same train-test split for both models
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Model 1: Word TF-IDF
word_model = Pipeline([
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

# Model 2: Word + Character TF-IDF
combined_features = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )),
    ("char", TfidfVectorizer(
        analyzer="char",
        max_features=15000,
        ngram_range=(2, 5),
        min_df=2,
        sublinear_tf=True
    ))
])

combined_model = Pipeline([
    ("features", combined_features),
    ("classifier", LinearSVC(
        C=0.1,
        class_weight="balanced",
        random_state=42
    ))
])

models = {
    "Word TF-IDF SVM": word_model,
    "Word + Character TF-IDF SVM": combined_model
}

results = []

for name, model in models.items():

    print(f"\nTraining: {name}")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=[0, 1, 2],
        zero_division=0
    )

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Hate Precision": precision[0],
        "Hate Recall": recall[0],
        "Hate F1": f1[0],
        "Macro F1": sum(f1) / 3
    })

    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "Hate Speech",
            "Offensive Language",
            "Neither"
        ],
        zero_division=0
    ))

# Display comparison
comparison = pd.DataFrame(results)

print("\n========== FINAL SVM COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

# Save results
comparison.to_csv(
    "reports/svm_model_comparison.csv",
    index=False
)

print("\nComparison saved to reports/svm_model_comparison.csv")