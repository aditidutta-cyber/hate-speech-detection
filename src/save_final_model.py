import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Load complete processed dataset
df = pd.read_csv("dataset/processed_tweets.csv")

X = df["cleaned_tweet"].fillna("")
y = df["class"]

# Selected Word TF-IDF + Linear SVM model
final_model = Pipeline([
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

# Train on all labelled data
print("Training selected Word TF-IDF SVM...")
final_model.fit(X, y)

# Save model
os.makedirs("models", exist_ok=True)

model_path = "models/hate_speech_model.joblib"
joblib.dump(final_model, model_path)

print("\nFinal model saved successfully!")
print("Model path:", model_path)
print("Training records:", len(X))
print("Model classes:", final_model.classes_)

# Verify saved model
loaded_model = joblib.load(model_path)

test_samples = [
    "I appreciate your help",
    "You are stupid",
    "Have a wonderful day"
]

predictions = loaded_model.predict(test_samples)

class_names = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

print("\n========== MODEL VERIFICATION ==========")

for tweet, prediction in zip(test_samples, predictions):
    print("Tweet:", tweet)
    print("Prediction:", class_names[prediction])
    print()

print("Model loading verification successful!")