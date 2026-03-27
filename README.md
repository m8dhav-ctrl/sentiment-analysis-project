# Sentiment Analysis on Reviews

## 📌 Project Overview

This project implements a Sentiment Analysis system that classifies text reviews as **Positive** or **Negative** using Natural Language Processing (NLP) and Machine Learning techniques. It processes raw text data, converts it into numerical features, and trains a model capable of predicting sentiment in real time.

---

## 🚀 Features

* Text cleaning and preprocessing
* Conversion of text data using TF-IDF vectorization
* Supervised machine learning using Logistic Regression
* Model evaluation with accuracy and classification metrics
* Real-time sentiment prediction via user input
* Model and vectorizer saving for reuse

---

## 🛠️ Tech Stack

* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn
* **Concepts:** NLP, TF-IDF, Classification

---

## 📂 Project Structure

```
sentiment-analysis-project/
│
├── data/                  # Dataset folder
├── src/
│   ├── preprocess.py      # Text cleaning logic
│   ├── train.py           # Model training script
│   └── predict.py         # Prediction script
│
├── model.pkl              # Saved trained model
├── vectorizer.pkl         # Saved TF-IDF vectorizer
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```
git clone https://github.com/your-username/sentiment-analysis-project.git
cd sentiment-analysis-project
```

### 2. Create virtual environment (optional but recommended)

```
python -m venv venv
venv\Scripts\activate      # On Windows
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train the model

```
python src/train.py
```

### Run prediction

```
python src/predict.py
```

---

## 🎯 Example Usage

**Input:**

```
This movie was absolutely amazing and inspiring!
```

**Output:**

```
Sentiment: Positive 😊
```

---

## 📊 Model Details

* **Algorithm:** Logistic Regression
* **Feature Extraction:** TF-IDF (Term Frequency–Inverse Document Frequency)
* **Dataset:** IMDb Movie Reviews (50,000 samples)
* **Accuracy:** ~85–90%

---

## 🧠 Key Concepts Used

* Text preprocessing (cleaning, normalization)
* Feature extraction using TF-IDF
* Supervised learning
* Train-test split for evaluation
* Model persistence using pickle

---

## 🔮 Future Improvements

* Use advanced models like LSTM or BERT
* Improve preprocessing (stopwords, stemming, lemmatization)
* Build a web interface using Streamlit or Flask
* Deploy the model online

---

## 👤 Author

Madhav
