from flask import Flask, render_template, request
import tensorflow as tf
import pickle
import numpy as np
from preproceess import clean_text   # ✅ fixed spelling
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load LSTM model
model = tf.keras.models.load_model("lstm_model.keras")

# Load tokenizer
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

MAX_LEN = 200

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        text = request.form["news"]

        # Preprocess
        clean = clean_text(text)

        # Tokenize + pad
        seq = tokenizer.texts_to_sequences([clean])
        padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

        # Predict
        prob = model.predict(padded)[0][0]
        pred = 1 if prob >= 0.5 else 0

        result = "Real News" if pred == 1 else "Fake News"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
