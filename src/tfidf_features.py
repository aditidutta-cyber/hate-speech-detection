import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load processed dataset
df = pd.read_csv("dataset/processed_tweets.csv")

# Select input and target
X = df["cleaned_tweet"].fillna("")
y = df["class"]

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

# Convert text into numerical features
X_tfidf = tfidf.fit_transform(X)

# Display results
print("\n========== TF-IDF RESULTS ==========")

print("Number of tweets:", X_tfidf.shape[0])
print("Number of features:", X_tfidf.shape[1])
print("Matrix shape:", X_tfidf.shape)

print("\nFirst 20 feature names:")
print(tfidf.get_feature_names_out()[:20])

print("\nFirst tweet vector:")
print(X_tfidf[0].toarray())

print("\nTF-IDF extraction completed!")