
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

df = pd.read_csv("../sample_data.csv")

vectorizer = TfidfVectorizer(max_features=100)
X = vectorizer.fit_transform(df["review_text"])
y = df["label"]

model = LogisticRegression()
model.fit(X,y)

pickle.dump(model, open("model.pkl","wb"))
pickle.dump(vectorizer, open("vectorizer.pkl","wb"))
print("trained")
