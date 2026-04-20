import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from preproceess import clean_text

df = pd.read_csv("news.csv")
df["clean_text"] = df["text"].apply(clean_text)

X = df["clean_text"]
y = df["label"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

tfidf = TfidfVectorizer(max_features=5000)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

model = LogisticRegression()
model.fit(X_train_vec,y_train)

pred = model.predict(X_test_vec)
print(classification_report(y_test,pred))

pickle.dump(model,open("tfidf_model.pkl","wb"))
pickle.dump(tfidf,open("tfidf.pkl","wb"))
