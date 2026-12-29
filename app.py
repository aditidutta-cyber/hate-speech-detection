import streamlit as st
import joblib
from src.preprocessing import clean_text
# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/hate_speech_model.joblib")

model = load_model()

# Class labels
class_labels = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

# Page configuration
st.set_page_config(
    page_title="Hate Speech Detection",
    page_icon="🛡️",
    layout="centered"
)

# Application title
st.title("🛡️ Hate Speech Detection System")

st.write(
    "Enter a tweet below to classify it as "
    "Hate Speech, Offensive Language, or Neither."
)

st.info(
    "This is an AI research prototype. "
    "Predictions may be incorrect and should not be "
    "used as the sole basis for moderation decisions."
)

# User input
tweet = st.text_area(
    "Enter your tweet:",
    placeholder="Type or paste a tweet here..."
)

# Prediction button
if st.button("Analyze Tweet"):

    if tweet.strip():

        cleaned_tweet = clean_text(tweet)
        prediction = model.predict([cleaned_tweet])[0]

        st.subheader("Prediction Result")

        if prediction == 0:
            st.error("Hate Speech detected")

        elif prediction == 1:
            st.warning("Offensive Language detected")

        else:
            st.success("Neither: No hate speech or offensive language detected")

        st.write("Predicted class:", class_labels[prediction])

    else:
        st.warning("Please enter a tweet first.")