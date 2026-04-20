import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from preproceess import clean_text   # ✅ fixed spelling
import pickle
# Load dataset
df = pd.read_csv("news.csv")

# Convert labels to numeric
df["label"] = df["label"].map({
    "FAKE": 0,
    "REAL": 1,
    "Fake": 0,
    "Real": 1
})

if df["label"].isnull().any():
    raise ValueError("❌ Some labels could not be mapped. Check dataset labels.")

df["label"] = df["label"].astype(np.int32)

# Clean text
df["clean_text"] = df["text"].apply(clean_text)

X = df["clean_text"].values
y = df["label"].values

# Tokenization
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(X)

sequences = tokenizer.texts_to_sequences(X)
padded = pad_sequences(sequences, maxlen=200, padding="post", truncating="post")

# Convert to numpy arrays
X = np.array(padded, dtype=np.int32)
y = np.array(y, dtype=np.int32)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# LSTM model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(5000, 128),
    tf.keras.layers.LSTM(128),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

# Train
model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)


pickle.dump(tokenizer, open("tokenizer.pkl", "wb"))
print("✅ Tokenizer saved as tokenizer.pkl")

# ✅ Save using new Keras format
model.save("lstm_model.keras")

print("✅ LSTM model trained and saved successfully in modern Keras format!")
