import pandas as pd
from preprocessing import clean_text, preprocess_text

# Load original dataset
df = pd.read_csv("dataset/labeled_data.csv")

# Preserve original tweets
df["original_tweet"] = df["tweet"]

# Apply text cleaning
df["cleaned_tweet"] = df["tweet"].apply(clean_text)

# Apply NLP preprocessing
results = df["tweet"].apply(preprocess_text)

df["tokens"] = results.apply(lambda x: x["tokens"])
df["stemmed"] = results.apply(lambda x: x["stemmed"])
df["lemmatized"] = results.apply(lambda x: x["lemmatized"])

# Display sample results
print("\n========== ORIGINAL VS PROCESSED ==========")

for i in range(5):
    print("\nOriginal:", df.loc[i, "original_tweet"])
    print("Cleaned:", df.loc[i, "cleaned_tweet"])
    print("Tokens:", df.loc[i, "tokens"])
    print("Stemmed:", df.loc[i, "stemmed"])
    print("Lemmatized:", df.loc[i, "lemmatized"])

# Save processed dataset
df.to_csv("dataset/processed_tweets.csv", index=False)

print("\n========== PROCESSING SUMMARY ==========")
print("Total tweets processed:", len(df))
print("Processed dataset saved successfully!")