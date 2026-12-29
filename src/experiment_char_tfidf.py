import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score

# Load dataset
df = pd.read_csv("dataset/processed_tweets.csv")

X = df["cleaned_tweet"].fillna("")
y = df["class"]

# Same stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Combine word and character features
features = FeatureUnion([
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

# Create model
model = Pipeline([
    ("features", features),
    ("classifier", LinearSVC(
        C=0.1,
        class_weight="balanced",
        random_state=42
    ))
])

print("Training word + character TF-IDF model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n========== WORD + CHARACTER TF-IDF RESULTS ==========")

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

print("Macro F1:",
      f1_score(y_test, predictions, average="macro"))
print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(y_test, predictions)

print(cm)

print("\nRows = Actual classes")
print("Columns = Predicted classes")
print("Class order: Hate Speech, Offensive Language, Neither")

print("\nExperiment completed!")