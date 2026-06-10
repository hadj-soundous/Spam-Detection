# 📧 Spam Detection using Machine Learning

A simple Machine Learning project that classifies messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) techniques and a Naive Bayes classifier.

## 🚀 Features

* Train a spam detection model on SMS/message datasets
* Predict whether a message is Spam or Ham
* Uses TF-IDF vectorization for text processing
* Machine Learning pipeline with Scikit-learn
* Save and load trained models using Joblib
* Beginner-friendly project structure

---

## 📂 Project Structure

```text
Spam-Detection/
│
├── dataset/
│   └── spam.csv
│
├── models/
│   └── spam_detector.pkl
│
├── train.py
├── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🛠️ Technologies Used

* Python 3.11
* Pandas
* NumPy
* Scikit-learn
* Joblib

---

## 📥 Installation

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Spam-Detection.git
cd Spam-Detection
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📊 Dataset

This project uses a spam message dataset containing labeled messages:

* spam → unwanted messages
* ham → legitimate messages

Example:

```text
spam, Congratulations! You won $1000!
ham, See you tomorrow.
```

---

## 🏋️ Train the Model

Run:

```bash
python train.py
```

Example output:

```text
Accuracy: 98.50%
Model saved successfully!
```

The trained model will be saved in:

```text
models/spam_detector.pkl
```

---

## 🔍 Test Predictions

Run:

```bash
python predict.py
```

Example:

```text
Enter message:
Congratulations! You won a free iPhone!

Prediction: spam
```

```text
Enter message:
Meeting at 2 PM tomorrow.

Prediction: ham
```

---

## 🧠 Machine Learning Pipeline

1. Load dataset
2. Clean and preprocess text
3. Convert text into numerical features using TF-IDF
4. Train a Multinomial Naive Bayes classifier
5. Evaluate accuracy
6. Save trained model

---

## 📈 Future Improvements

* Flask web application
* Email spam filtering
* Deep Learning implementation
* Arabic and French spam detection
* Better text preprocessing
* Model deployment

---

## 👩‍💻 Author

Soundous Hadj

Computer Science Student specializing in Artificial Intelligence and its Applications.
