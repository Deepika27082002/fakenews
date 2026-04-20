from flask import Flask, render_template, request
import pickle
from preproceess import clean_text

app = Flask(__name__)

model = pickle.load(open("tfidf_model.pkl","rb"))
tfidf = pickle.load(open("tfidf.pkl","rb"))

@app.route("/", methods=["GET","POST"])
def home():
    result=""
    if request.method=="POST":
        text=request.form["news"]
        clean=clean_text(text)
        vec=tfidf.transform([clean])
        pred=model.predict(vec)[0]
        result="Real News" if pred==1 else "Fake News"
    return render_template("index.html", result=result)

app.run(debug=True)
