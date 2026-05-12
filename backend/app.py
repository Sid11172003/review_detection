from flask import Flask, request, jsonify
import pickle
import os

from utils import (
    compute_features,
    explain_prediction,
    extract_image_feature,
    get_top_shap_words
)
from database import insert_review, fetch_reviews, get_user_review_count

print("Starting Flask Server...")

app = Flask(__name__)

# ---------------- LOAD MODEL ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(BASE_DIR, "../model/model.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(BASE_DIR, "../model/vectorizer.pkl"), "rb"))

# ---------------- HOME ----------------
@app.route("/")
def home():
    return "API Running "

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # ---------- INPUT ----------
        text = request.form.get("text")
        rating = int(request.form.get("rating"))
        username = request.form.get("username")

        # Handle missing username
        if not username:
            username = "anonymous"

        # Image
        image = request.files.get("image")
        image_flag = 1 if image else 0

        # ---------- FEATURES ----------
        features = compute_features(text, rating)

        features["review_length"] = len(text)
        features["image_present"] = image_flag

        # Image feature
        image_score = extract_image_feature(image) if image else 0
        features["image_score"] = image_score

        # User behavior
        user_activity = get_user_review_count(username)
        features["user_activity"] = user_activity

        # ---------- MODEL ----------
        vec = vectorizer.transform([text])
        prob = model.predict_proba(vec)[0][1]  # fake probability

        # ---------- HYBRID LOGIC ----------
        fake_score = prob

        if len(text) < 20:
            fake_score += 0.2

        if text.lower().count("very") > 2:
            fake_score += 0.2

        if text.lower().count("good") > 3:
            fake_score += 0.2

        if features["sentiment"] > 0.8:
            fake_score += 0.2

        if user_activity > 5:
            fake_score += 0.2

        if image_flag == 0:
            fake_score += 0.1

        # Final decision
        pred = "Fake" if fake_score > 0.6 else "Real"

        # ---------- TRUST SCORE ----------
        trust = int((1 - fake_score) * 100)
        trust = max(0, min(trust, 100))

        # ---------- EXPLANATION ----------
        explanation = explain_prediction(text, features)
        # ---------- SHAP ----------
    
        top_words = get_top_shap_words(model, vectorizer, text)

        # ---------- SAVE TO DB ----------
        insert_review(
            text,
            pred,
            trust,
            features["sentiment"],
            username,
            image_flag,
            len(text),
            user_activity,
            image_score
        )

        # ---------- RESPONSE ----------
        return jsonify({
            "prediction": pred,
            "trust_score": trust,
            "sentiment": features["sentiment"],
            "user_activity": user_activity,
            "image_used": image_flag,
            "explanation": explanation,
             "top_words": top_words
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# ---------------- GET ALL REVIEWS ----------------
@app.route("/all_reviews")
def all_reviews():
    try:
        data = fetch_reviews()
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)})
    # ---------------- MODEL STATUS ----------------
@app.route("/model_status")
def model_status():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None
    })

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=False, use_reloader=False, port=5000)