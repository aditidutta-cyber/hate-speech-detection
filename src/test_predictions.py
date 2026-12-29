import joblib
from preprocessing import clean_text

model = joblib.load("models/hate_speech_model.joblib")

test_sentences = [
    "I love u",
    "I love you",
    "love u",
    "you are amazing",
    "you are an idiot",
    "I hate everyone",
    "have a wonderful day",
    "thank you so much",
    "you are stupid"
]

labels = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

print("\n========== PREDICTION TESTING ==========\n")

for sentence in test_sentences:
    cleaned = clean_text(sentence)
    prediction = model.predict([cleaned])[0]

    print("Input:", sentence)
    print("Cleaned:", cleaned)
    print("Prediction:", labels[prediction])
    print("-" * 45)