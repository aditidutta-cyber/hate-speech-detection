import pandas as pd
df = pd.read_csv("dataset/processed_tweets.csv")

patterns = [
    "love u",
    "love you",
    "i love",
    "thank you",
    "you are amazing"
]

labels = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

for phrase in patterns:

    matches = df[
        df["cleaned_tweet"].str.contains(
            phrase,
            case=False,
            regex=False,
            na=False
        )
    ]

    print("\n" + "=" * 50)
    print("Phrase:", phrase)
    print("Total matching tweets:", len(matches))

    if len(matches) > 0:
        print("\nLabel distribution:")

        counts = matches["class"].value_counts().sort_index()

        for class_id, count in counts.items():
            print(labels[class_id], ":", count)

        print("\nSample matching tweets:")

        for _, row in matches.iterrows():
            print("Tweet:", row["cleaned_tweet"])
            print("Label:", labels[row["class"]])
            print("-" * 50)

print("\nDataset phrase inspection completed!")