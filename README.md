# 📊 Sentiment Analysis Web Application

A clean and simple web application that uses Machine Learning to analyze customer reviews and predict whether they are **Positive** or **Negative**. 

This project was built as a Capstone Project, utilizing the structural blueprint and tutorials provided by **Satyajit Pattnaik**.

---

## Key Features

- **Two Ways to Predict:**
  1. **Single Text:** Type or paste any sentence to get an instant sentiment prediction.
  2. **Bulk CSV Upload:** Upload an entire spreadsheet (`.csv`) of reviews. The app processes all of them at once.
- **Instant Chart Visuals:** Displays a dynamic pie chart breakdown of your data on the screen immediately after your CSV finishes processing.
- **Easy File Download:** Automatically generates a downloadable CSV file containing all your reviews with their new prediction labels attached.

---

## Tech Stack

- **Frontend:** HTML5, Tailwind CSS, JavaScript (Fetch API)
- **Backend:** Python, Flask
- **Machine Learning & Data:** Scikit-Learn (Random Forest), Pandas, NLTK

---

## Project Structure

```text
├── Models/
│   ├── model_rf.pkl           # Pre-trained Random Forest Model
│   ├── scaler.pkl             # Data Scaler 
│   └── countVectorizer.pkl    # Text Vectorizer
├── templates/
│   └── landing.html           # Tailwind CSS Web Page UI
├── api.py                     # Flask Backend Server & Machine Learning Code
├── requirements.txt           # Required Python Packages
└── README.md                  # Project Documentation