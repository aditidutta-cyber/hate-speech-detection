# 🛡️ Hate Speech Detection System

An NLP and Machine Learning project that classifies Twitter text into three categories: **Hate Speech, Offensive Language, and Neither**.

## 🌐 Live Application

**Try the application:** https://aditi-hate-speech-detection.streamlit.app

**GitHub Repository:** https://github.com/aditidutta-cyber/hate-speech-detection

## 📌 Project Overview

The Hate Speech Detection System uses Natural Language Processing (NLP) and a Linear Support Vector Machine (SVM) classifier to identify potentially harmful language in tweets.

The project includes text preprocessing, TF-IDF feature extraction, model training, evaluation, error analysis, and an interactive Streamlit application.

## 🎯 Objectives

- Build a machine learning model for tweet classification.
- Apply NLP techniques to clean and preprocess text.
- Compare multiple classification algorithms.
- Evaluate model performance using appropriate metrics.
- Develop an interactive web application for predictions.

## 🗂️ Dataset

The project uses the Davidson Hate Speech and Offensive Language dataset.

- Total records: 24,783
- Total classes: 3
- Input feature: Tweet text
- Target feature: Class label

| Class | Label | Records |
|---|---:|---:|
| Hate Speech | 0 | 1,430 |
| Offensive Language | 1 | 19,190 |
| Neither | 2 | 4,163 |

## ⚙️ Technologies Used

- Python 3.11
- Pandas and NumPy
- NLTK
- Scikit-learn
- TF-IDF Vectorizer
- Linear Support Vector Machine
- Matplotlib and Seaborn
- Streamlit
- Joblib

## 🔄 Project Workflow

1. Dataset collection and inspection.
2. Exploratory Data Analysis (EDA).
3. Text cleaning and preprocessing.
4. Tokenization, stemming and lemmatization.
5. TF-IDF feature extraction.
6. Stratified train-test splitting.
7. Training Logistic Regression, Naive Bayes and Linear SVM.
8. Hyperparameter tuning.
9. Model comparison and error analysis.
10. Saving the selected model.
11. Building and deploying an interactive Streamlit application.

## 🧠 Final Model

**Selected algorithm:** Linear Support Vector Machine (LinearSVC)

**Feature extraction:** Word-level TF-IDF

Configuration:
- Maximum features: 10,000
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Maximum document frequency: 0.95
- C: 0.1
- Class weighting: Balanced

The final pipeline was trained on all 24,783 labelled records and saved as:

`models/hate_speech_model.joblib`

## 📊 Model Evaluation

The selected Word TF-IDF SVM was evaluated on a stratified test set of 4,957 tweets.

| Metric | Score |
|---|---:|
| Accuracy | 89.39% |
| Macro F1 | 0.7467 |
| Hate Speech Precision | 47.53% |
| Hate Speech Recall | 43.71% |
| Hate Speech F1 | 45.54% |

### Model Comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Word TF-IDF SVM | 89.39% |


### Application Screenshots

**Homepage**

![Hate Speech Detection Homepage](screenshots/homepage.png)

**Prediction Result**

![Hate Speech Detection Prediction](screenshots/prediction-result.png)