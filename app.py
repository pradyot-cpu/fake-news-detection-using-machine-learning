import os
import re
import string
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier

app = Flask(__name__)

# Text cleaning helper
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Train/Load model pipeline
def get_model():
    if os.path.exists("model.pkl") and os.path.exists("tfidf.pkl"):
        model = joblib.load("model.pkl")
        tfidf = joblib.load("tfidf.pkl")
    else:
        # Dummy baseline data to train if no saved model exists yet
        sample_data = {
            'text': [
                "President signs new infrastructure bill after bipartisan senate agreement.",
                "Breaking: Aliens land in downtown London and take over government building!",
                "Scientists discover promising new solar panel technology with 40% efficiency.",
                "Secret miracle cure for all diseases hidden by pharmaceutical companies!",
                "Central bank keeps interest rates unchanged amid stable inflation metrics.",
                "Shocking news: Eating this common spice cures diabetes in 24 hours guaranteed!"
            ],
            'label': ['REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE']
        }
        df = pd.DataFrame(sample_data)
        df['clean_text'] = df['text'].apply(clean_text)
        
        tfidf = TfidfVectorizer(stop_words='english', max_df=0.7)
        X = tfidf.fit_transform(df['clean_text'])
        
        model = PassiveAggressiveClassifier(max_iter=50, random_state=42)
        model.fit(X, df['label'])
        
        # Save trained artifacts
        joblib.dump(model, "model.pkl")
        joblib.dump(tfidf, "tfidf.pkl")
        
    return model, tfidf

model, tfidf = get_model()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    news_text = data.get("text", "")

    if not news_text.strip():
        return jsonify({"error": "Please paste or type some text first."}), 400

    cleaned = clean_text(news_text)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    return jsonify({
        "prediction": prediction,
        "clean_text": cleaned
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)