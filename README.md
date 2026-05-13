# 📩 SMS Spam Detection ML Pipeline & Web App

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange?logo=scikit-learn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-lightgrey?logo=flask&logoColor=black)
![NLTK](https://img.shields.io/badge/NLTK-NLP-green)

An end-to-end Machine Learning project that classifies SMS messages as either **Spam** or **Not Spam (Ham)**. This project includes a complete Natural Language Processing (NLP) pipeline, hyperparameter tuning, and a sleek, interactive web interface built with Flask.

## 🌟 Features

* **Custom NLP Preprocessing:** Tokenization, stop-word removal, regex cleaning, and stemming using `NLTK`.
* **Optimized ML Pipeline:** Utilizes `CountVectorizer` and a `MultinomialNB` (Naive Bayes) classifier.
* **Hyperparameter Tuning:** Implements `GridSearchCV` with 5-fold cross-validation to maximize the F1-Score.
* **Interactive Web UI:** A modern, glassmorphism-styled web dashboard to test the model in real-time.

---

## 📂 Project Structure

```text
sms_spam_detection/
│
├── app.py                        # Flask web server and API
├── download_dataset.py           # Script to fetch the UCI dataset
├── load_dataset.py               # Data loading and preprocessing logic
├── train_model.py                # ML Pipeline and GridSearchCV tuning
├── save_model.py                 # Exports the best model using joblib
├── model_test.py                 # CLI script to test the model on custom text
├── spam_detection_model.joblib   # The saved, pre-trained ML model
├── requirements.txt              # Project dependencies
└── templates/
    └── index.html                # Frontend HTML/CSS/JS for the web UI
```

## ⚙️ Installation & Setup

1. Clone the repository

   ```bash
   git clone https://github.com/iatifahmad/sms_spam_detection
   cd sms_spam_detection
   ```

2. Create a virtual environment (Recommended)

   ```bash
   python -m venv env
   # On Windows:
   env\Scripts\activate
   # On macOS/Linux:
   source env/bin/activate
   ```

3. Install dependencies

   Make sure you have a requirements.txt file (see below) and install the packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Download NLTK Data

   Before running the scripts, you need to download the necessary NLTK corpora. Open your terminal, type python, and run:

   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   exit()
   ```

## 🚀 How to Run the Project

You can run this project in two ways: training the model from scratch, or jumping straight to the web interface using the pre-trained model.

### Option A: Train the Model from Scratch

If you want to understand how the data is processed and the model is trained, run the scripts in this order:

- Download the Data: Fetches the UCI SMS Spam Collection.

  ```bash
  python download_dataset.py
  ```

- Train & Tune the Model: Runs the preprocessing, builds the pipeline, and performs Grid Search CV.

  ```bash
  python train_model.py
  ```

- Save the Model: Exports the optimized model as a .joblib file.

  ```bash
  python save_model.py
  ```

- Test Locally (CLI): Tests the saved model against a set of predefined messages in the terminal.

  ```bash
  python model_test.py
  ```

### Option B: Run the Web Dashboard

If you just want to interact with the model visually, you can launch the Flask web server.

- Start the Flask server:

  ```bash
  python app.py
  ```

- Open your web browser and navigate to:

  ```
  http://127.0.0.1:5000/
  ```

- Paste any text message into the dashboard and click Analyze Message to see the spam prediction and confidence scores!