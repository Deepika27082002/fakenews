# 📰 Fake News Detection System (NLP + ML + BERT)

An end-to-end **Fake News Detection System** that uses **Machine
Learning and Transformer-based models (BERT)** to classify news articles
as *Real* or *Fake*. It also includes a **Streamlit web application**
for real-time predictions.

------------------------------------------------------------------------

## 🚀 Features

-   🔍 Text Classification using:
    -   TF-IDF + Logistic Regression
    -   TF-IDF + XGBoost
    -   Fine-tuned BERT model\
-   📊 Performance:
    -   ML Models: **91% accuracy**
    -   BERT Model: **95% accuracy**\
-   🌐 Interactive Streamlit Web App:
    -   Real-time prediction
    -   Model selection (ML / BERT)
    -   Confidence scores
    -   Explainable outputs\
-   📈 Evaluation Metrics:
    -   Precision, Recall, F1-score
    -   Confusion Matrix

------------------------------------------------------------------------

## 🛠️ Tech Stack

-   Python\
-   Scikit-learn\
-   XGBoost\
-   Hugging Face Transformers\
-   Pandas, NumPy\
-   Streamlit

------------------------------------------------------------------------

## 📂 Project Structure

fakenews/ │ ├── data/\
├── models/\
├── notebooks/\
├── app.py\
├── train_ml.py\
├── train_bert.py\
├── utils.py\
└── README.md

------------------------------------------------------------------------

## ⚙️ Installation

### Clone the repository

git clone https://github.com/Deepika27082002/fakenews.git\
cd fakenews

### Create environment

conda create -n fakenews python=3.9\
conda activate fakenews

### Install dependencies

pip install -r requirements.txt

------------------------------------------------------------------------

## ▶️ Run the Application

streamlit run app.py

Open: http://localhost:8501

------------------------------------------------------------------------

## 🧠 Models Used

Machine Learning: - Logistic Regression\
- XGBoost\
- TF-IDF

Deep Learning: - BERT (fine-tuned)

------------------------------------------------------------------------

## 📊 Metrics

-   Accuracy\
-   Precision\
-   Recall\
-   F1-score

------------------------------------------------------------------------

## 🔮 Future Improvements

-   API integration\
-   Explainability (SHAP/LIME)\
-   Cloud deployment\
-   Multilingual support

------------------------------------------------------------------------

## 👩‍💻 Author

Deepika Yadav
