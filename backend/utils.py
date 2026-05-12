from textblob import TextBlob
from PIL import Image
import numpy as np


# ---------------- IMAGE FEATURE ----------------
def extract_image_feature(image):
    try:
        img = Image.open(image).convert("RGB")
        img = img.resize((64, 64))
        arr = np.array(img)
        return float(arr.mean())
    except Exception as e:
        print("Image processing error:", e)
        return 0.0


# ---------------- TEXT FEATURES ----------------
def compute_features(text, rating):
    try:
        sentiment = TextBlob(text).sentiment.polarity
    except Exception:
        sentiment = 0.0

    return {
        "sentiment": sentiment,
        "rating": rating
    }


# ---------------- EXPLANATION ----------------
def explain_prediction(text, features):
    reasons = []
    text_lower = text.lower()

    if len(text.strip()) < 20:
        reasons.append("Review is too short")

    if text_lower.count("very") > 2:
        reasons.append("Repeated word: very")

    if text_lower.count("good") > 3:
        reasons.append("Repeated word: good")

    if features.get("sentiment", 0) > 0.8:
        reasons.append("Overly positive sentiment")

    if features.get("user_activity", 0) > 5:
        reasons.append("High review activity detected")

    if features.get("image_present", 0) == 0:
        reasons.append("No image uploaded")

    if not reasons:
        return "Looks like a genuine review"

    return ", ".join(reasons)


# ---------------- TOP WORDS / EXPLANABILITY ----------------
def get_top_shap_words(model, vectorizer, text, top_n=5):
    """
    Returns top influential words for linear text models like LogisticRegression.
    This is more reliable than SHAP for the current TF-IDF + logistic regression pipeline.
    """
    try:
        if not hasattr(model, "coef_"):
            return []

        feature_names = vectorizer.get_feature_names_out()
        tfidf_vec = vectorizer.transform([text])

        # For binary classification, use positive class weights
        coef = model.coef_[0]

        # Keep only words present in the text
        indices = tfidf_vec.nonzero()[1]
        if len(indices) == 0:
            return []

        contributions = []
        for idx in indices:
            if idx < len(feature_names):
                word = feature_names[idx]
                impact = float(tfidf_vec[0, idx] * coef[idx])
                contributions.append({
                    "word": word,
                    "impact": round(impact, 4)
                })

        # Sort by absolute impact
        contributions = sorted(contributions, key=lambda x: abs(x["impact"]), reverse=True)

        return contributions[:top_n]

    except Exception as e:
        print("TOP WORDS ERROR:", e)
        return []