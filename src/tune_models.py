import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score

# Load dataset
df = pd.read_csv("dataset/processed_tweets.csv")

X = df["cleaned_tweet"].fillna("")
y = df["class"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Models and parameter grids
experiments = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, random_state=42),
        {
            "classifier__C": [0.5, 1.0, 2.0],
            "classifier__class_weight": ["balanced", None]
        }
    ),
    "Linear SVM": (
        LinearSVC(random_state=42),
        {
            "classifier__C": [0.1, 0.5, 1.0, 2.0],
            "classifier__class_weight": ["balanced", None]
        }
    )
}

for name, (classifier, parameters) in experiments.items():

    print("\n" + "=" * 55)
    print("Tuning:", name)
    print("=" * 55)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ("classifier", classifier)
    ])

    search = GridSearchCV(
        pipeline,
        parameters,
        scoring="f1_macro",
        cv=5,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    print("\nBest parameters:", search.best_params_)
    print("Best cross-validation Macro F1:", search.best_score_)

    predictions = search.best_estimator_.predict(X_test)

    print("\nTest classification report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=[
            "Hate Speech",
            "Offensive Language",
            "Neither"
        ],
        zero_division=0
    ))

    print("Test Macro F1:",
          f1_score(y_test, predictions, average="macro"))

print("\nHyperparameter tuning completed!")