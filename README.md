# 🛡️ Hate Speech Detection System

An NLP and Machine Learning project that classifies Twitter text into three categories: **Hate Speech, Offensive Language, and Neither**.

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
11. Building an interactive Streamlit application.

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
| Word TF-IDF SVM | 89.39% | 0.7467 |
| Word + Character TF-IDF SVM | 89.59% | 0.7506 |

The Word TF-IDF SVM was selected because it achieved better Hate Speech precision and Hate Speech F1, aligning with the project's preference for avoiding excessive false-positive Hate Speech predictions.

## 🌐 Streamlit Application

The application allows users to enter a tweet and receive one of three predictions:

- Hate Speech
- Offensive Language
- Neither

### Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/aditidutta-cyber/hate-speech-detection.git
cd hate-speech-detection
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn streamlit joblib
```

**5. Launch the application**

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## 📁 Project Structure

```text
Hate_Speech_Detection/
│
├── dataset/
│   ├── labeled_data.csv
│   └── processed_tweets.csv
│
├── models/
│   └── hate_speech_model.joblib
│
├── notebooks/
│
├── reports/
│   ├── class_distribution.png
│   ├── tweet_length_distribution.png
│   ├── model_comparison.csv
│   ├── svm_model_comparison.csv
│   └── misclassified_tweets.csv
│
├── src/
│   ├── preprocessing.py
│   ├── preprocess_dataset.py
│   ├── inspect_dataset.py
│   ├── eda.py
│   ├── tfidf_features.py
│   ├── train_logistic_regression.py
│   ├── train_naive_bayes.py
│   ├── train_svm.py
│   ├── tune_models.py
│   ├── compare_models.py
│   ├── compare_svm_models.py
│   ├── error_analysis.py
│   └── save_final_model.py
│
├── app.py
└── README.md
```

## ⚠️ Limitations

- The dataset contains significantly imbalanced classes.
- Hate Speech detection performance remains limited.
- Context, sarcasm, spelling variations and ambiguous expressions can affect predictions.
- The model may confuse offensive language with hate speech.
- Predictions should not be treated as definitive moderation decisions.

This application is an educational research prototype, not a production-ready moderation system.

## 🚀 Future Improvements

- Improve minority-class classification.
- Explore contextual NLP models such as BERT.
- Add confidence and uncertainty analysis.
- Expand testing on diverse and contemporary text.
- Deploy the application publicly.
- Improve interpretability and error analysis.

## 👩‍💻 Author

**Aditi Dutta**

B.Tech Computer Science and Engineering

GitHub: https://github.com/aditidutta-cyber

---

*Developed as a Natural Language Processing and Machine Learning project.*