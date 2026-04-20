import shap
import pickle

model = pickle.load(open("tfidf_model.pkl","rb"))
tfidf = pickle.load(open("tfidf.pkl","rb"))

sample_text = ["Aliens landed in Delhi yesterday"]
sample_vec = tfidf.transform(sample_text)

explainer = shap.Explainer(model, tfidf.transform(["test sample"]))
shap_values = explainer(sample_vec)

shap.plots.text(shap_values[0])
