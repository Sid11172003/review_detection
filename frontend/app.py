import os
import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

try:
    from wordcloud import WordCloud
except Exception:
    WordCloud = None

API_URL = "http://127.0.0.1:5000"

st.set_page_config(
    page_title="Multimodal Fake Review Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- THEME ----------------
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #f8fbff 0%, #eef4ff 100%);
        }

        .block-container {
            padding-top: 1rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }

        .hero {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 55%, #2563eb 100%);
            color: white;
            border-radius: 24px;
            padding: 1.5rem 1.6rem;
            box-shadow: 0 14px 40px rgba(37, 99, 235, 0.18);
            margin-bottom: 1rem;
        }

        .hero h1 {
            font-size: 2.15rem;
            margin: 0;
            line-height: 1.15;
        }

        .hero p {
            margin: 0.45rem 0 0 0;
            opacity: 0.92;
            font-size: 1rem;
        }

        .card, .soft-card {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 20px;
            padding: 1rem 1.1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
            backdrop-filter: blur(6px);
        }

        .metric-title {
            font-size: 0.86rem;
            color: #64748b;
            margin-bottom: 0.2rem;
        }

        .metric-value {
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1.05;
            color: #0f172a;
        }

        .metric-sub {
            font-size: 0.8rem;
            color: #94a3b8;
            margin-top: 0.2rem;
        }

        .section-title {
            font-size: 1.2rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.55rem 0;
        }

        .section-subtitle {
            color: #64748b;
            margin-top: -0.15rem;
            margin-bottom: 0.9rem;
            font-size: 0.92rem;
        }

        .pill {
            display: inline-block;
            padding: 0.34rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
        }

        .pill-blue { background: #dbeafe; color: #1d4ed8; }
        .pill-green { background: #dcfce7; color: #166534; }
        .pill-amber { background: #fef3c7; color: #92400e; }
        .pill-slate { background: #e2e8f0; color: #334155; }

        .stButton > button {
            width: 100%;
            border-radius: 14px;
            padding: 0.75rem 1rem;
            font-weight: 700;
            border: none;
            background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%);
            color: white;
        }

        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 10px 18px rgba(37, 99, 235, 0.22);
        }

        .footer {
            text-align: center;
            color: #64748b;
            font-size: 0.9rem;
            padding: 1rem 0 0.5rem 0;
        }

        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8fbff 0%, #eff6ff 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.18);
        }

        .sidebar-note {
            font-size: 0.88rem;
            color: #475569;
            line-height: 1.45;
        }

        .final-banner {
            border-radius: 16px;
            padding: 0.9rem 1rem;
            font-size: 1.05rem;
            font-weight: 700;
            text-align: center;
            margin: 0.5rem 0 0.8rem 0;
        }

        .final-fake {
            background: #fee2e2;
            color: #991b1b;
            border: 1px solid #fecaca;
        }

        .final-real {
            background: #dcfce7;
            color: #166534;
            border: 1px solid #bbf7d0;
        }

        .small-caption {
            font-size: 0.8rem;
            color: #64748b;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- HELPERS ----------------
def safe_request(method, endpoint, **kwargs):
    try:
        url = f"{API_URL}{endpoint}"
        if method.lower() == "post":
            return requests.post(url, timeout=30, **kwargs)
        return requests.get(url, timeout=30, **kwargs)
    except Exception as e:
        st.error(f"Backend connection error: {e}")
        return None


def render_metric_card(title, value, subtext=""):
    st.markdown(
        f"""
        <div class="soft-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(text, kind="blue"):
    st.markdown(
        f'<span class="pill pill-{kind}">{text}</span>',
        unsafe_allow_html=True
    )


def pretty_int(x):
    try:
        return f"{int(x)}"
    except Exception:
        return "0"


def safe_float(x, digits=2):
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return f"{0:.{digits}f}"


def normalize_prediction(pred):
    if not pred:
        return "N/A"
    pred = str(pred).strip().lower()
    if pred == "fake":
        return "Fake"
    if pred == "real":
        return "Real"
    return str(pred).title()


# ---------------- HEADER ----------------
st.markdown(
    """
    <div class="hero">
        <h1>🛡️ Multimodal Fake Review Detection</h1>
        <p>Analyze review text, rating, username, and image signals in one polished dashboard.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("### Review Input")
    st.markdown(
        """
        <div class="sidebar-note">
            Enter the review details, upload an image if available, and run the model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "review_text" not in st.session_state:
        st.session_state["review_text"] = ""
    if "review_rating" not in st.session_state:
        st.session_state["review_rating"] = 3
    if "review_username" not in st.session_state:
        st.session_state["review_username"] = ""

    # Sample review buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Use Fake Example"):
            st.session_state["review_text"] = (
                "Very very very good product amazing amazing amazing best product ever!!!"
            )
            st.rerun()

    with col2:
        if st.button("Use Real Example"):
            st.session_state["review_text"] = (
                "The product quality was good and delivery was on time. "
                "Packaging was also satisfactory."
            )
            st.rerun()

    text = st.text_area(
        "Review Text",
        height=170,
        placeholder="Write or paste the review here...",
        key="review_text",
    )
    rating = st.slider("Rating", 1, 5, key="review_rating")
    username = st.text_input("Username", placeholder="Enter username", key="review_username")
    image = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"], key="review_image")

    st.markdown("---")
    st.markdown("### Quick Tips")
    st.markdown("• Longer, natural reviews usually look more trustworthy.")
    st.markdown("• Repeated words or overly positive text may look suspicious.")
    st.markdown("• Uploading an image can improve the multimodal signal.")
    st.markdown("• Keep the backend running before opening the frontend.")

    st.markdown("---")
    if st.button("Clear Input"):
        st.session_state["review_text"] = ""
        st.session_state["review_rating"] = 3
        st.session_state["review_username"] = ""
        if "review_image" in st.session_state:
            del st.session_state["review_image"]
        st.rerun()

# ---------------- TOP LAYOUT ----------------
left, right = st.columns([1.2, 0.8], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Review Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Fill the inputs and analyze the review using the model.</div>',
        unsafe_allow_html=True,
    )

    top_row1, top_row2 = st.columns([0.62, 0.38], gap="medium")
    with top_row1:
        if image:
            st.image(image, caption="Uploaded image preview", use_container_width=True)
        else:
            st.info("No image uploaded yet.")

    with top_row2:
        st.markdown("**Analysis Summary**")
        render_badge("Text + Rating", "blue")
        render_badge("Username Check", "green")
        render_badge("Image Signal", "amber")
        render_badge("Explainability", "slate")
        st.markdown("<br>", unsafe_allow_html=True)
        analyze = st.button("Analyze Review")

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">What the model uses</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Inputs and signals used by the detection pipeline.</div>',
        unsafe_allow_html=True,
    )
    st.write("• Text sentiment")
    st.write("• Review length")
    st.write("• Image presence")
    st.write("• User activity")
    st.write("• Top influential words")
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Project Stack**")
    st.write("Flask, Streamlit, MySQL, scikit-learn, Matplotlib")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- ANALYSIS ----------------
if analyze:
    if not text.strip():
        st.warning("Please enter review text before analyzing.")
    else:
        with st.spinner("AI model is analyzing the review..."):
            files = {"image": image} if image else None
            response = safe_request(
                "post",
                "/predict",
                data={
                    "text": text,
                    "rating": rating,
                    "username": username or "anonymous",
                },
                files=files,
            )

        if response is not None:
            try:
                result = response.json()
            except Exception:
                st.error("Invalid response from backend.")
                result = None

            if result and "error" in result:
                st.error(result["error"])

            elif result:
                st.success("Analysis complete")

                pred = normalize_prediction(result.get("prediction"))
                trust = int(result.get("trust_score", 0))
                sentiment = float(result.get("sentiment", 0))
                activity = int(result.get("user_activity", 0))
                explanation = result.get("explanation", "No explanation available.")
                image_used = int(result.get("image_used", 0))
                top_words = result.get("top_words", [])

                # ---------------- CONFIDENCE LABEL ----------------
                if trust >= 80:
                    confidence = "Highly Reliable"
                elif trust >= 50:
                    confidence = "Moderately Reliable"
                else:
                    confidence = "Suspicious Review"

                # ---------------- SENTIMENT LABEL ----------------
                if sentiment > 0.3:
                    sentiment_label = "Positive"
                elif sentiment < -0.3:
                    sentiment_label = "Negative"
                else:
                    sentiment_label = "Neutral"

                # ---------------- RISK LEVEL ----------------
                if trust >= 80:
                    risk = "Low Risk"
                elif trust >= 50:
                    risk = "Medium Risk"
                else:
                    risk = "High Risk"

                # ---------------- METRIC CARDS ----------------
                m1, m2, m3, m4 = st.columns(4)

                with m1:
                    render_metric_card("Prediction", pred, "Final classification")

                with m2:
                    render_metric_card(
                        "Trust Score",
                        f"{trust}%",
                        "Higher means more reliable"
                    )

                with m3:
                    render_metric_card(
                        "Sentiment",
                        safe_float(sentiment),
                        f"{sentiment_label} sentiment"
                    )

                with m4:
                    render_metric_card(
                        "User Activity",
                        pretty_int(activity),
                        "Past review count"
                    )

                # ---------------- FINAL RESULT BANNER ----------------
                if pred == "Fake":
                    st.markdown(
                        """
                        <div style="
                            background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
                            border: 2px solid #ef4444;
                            color: #991b1b;
                            padding: 1rem;
                            border-radius: 18px;
                            text-align: center;
                            font-size: 1.25rem;
                            font-weight: 800;
                            margin-top: 0.8rem;
                            margin-bottom: 1rem;
                            box-shadow: 0 8px 24px rgba(239, 68, 68, 0.15);
                        ">
                            🚨 FAKE REVIEW DETECTED
                            <br>
                            <span style="font-size:0.95rem; font-weight:600;">
                                This review contains suspicious patterns and low trust indicators.
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div style="
                            background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
                            border: 2px solid #22c55e;
                            color: #166534;
                            padding: 1rem;
                            border-radius: 18px;
                            text-align: center;
                            font-size: 1.25rem;
                            font-weight: 800;
                            margin-top: 0.8rem;
                            margin-bottom: 1rem;
                            box-shadow: 0 8px 24px rgba(34, 197, 94, 0.15);
                        ">
                            ✅ GENUINE REVIEW DETECTED
                            <br>
                            <span style="font-size:0.95rem; font-weight:600;">
                                This review appears natural and trustworthy based on the analysis.
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # ---------------- EXTRA ANALYSIS INFO ----------------
                info1, info2, info3 = st.columns(3)

                with info1:
                    st.info(f"Confidence Level: {confidence}")

                with info2:
                    if sentiment_label == "Positive":
                        st.success(f"Sentiment Type: {sentiment_label}")
                    elif sentiment_label == "Negative":
                        st.error(f"Sentiment Type: {sentiment_label}")
                    else:
                        st.warning(f"Sentiment Type: {sentiment_label}")

                with info3:
                    if risk == "Low Risk":
                        st.success(f"Risk Level: {risk}")
                    elif risk == "Medium Risk":
                        st.warning(f"Risk Level: {risk}")
                    else:
                        st.error(f"Risk Level: {risk}")

                # ---------------- TRUST SCORE BAR ----------------
                st.progress(max(0, min(trust, 100)) / 100.0)
                st.caption("Trust score shown as a progress bar.")

                tab1, tab2, tab3 = st.tabs(["Explanation", "Top Words", "Raw Result"])

                with tab1:
                    c1, c2 = st.columns([0.7, 0.3], gap="large")
                    with c1:
                        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
                        st.markdown("**Model Explanation**")
                        st.write(explanation)
                        st.markdown("</div>", unsafe_allow_html=True)

                    with c2:
                        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
                        st.markdown("**Signal Check**")
                        if image_used == 1:
                            st.success("Image was included.")
                        else:
                            st.warning("No image was uploaded.")
                        st.info(f"Rating received: {rating}")
                        st.info(f"Username: {username or 'anonymous'}")
                        st.markdown("</div>", unsafe_allow_html=True)

                with tab2:
                    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
                    st.markdown("**Top Influential Words**")

                    if top_words:
                        shap_df = pd.DataFrame(top_words)

                        if "word" not in shap_df.columns and len(shap_df.columns) >= 2:
                            shap_df.columns = ["word", "impact"][: len(shap_df.columns)]

                        if "impact" in shap_df.columns:
                            shap_df["impact"] = pd.to_numeric(shap_df["impact"], errors="coerce").fillna(0.0)

                        st.dataframe(shap_df, use_container_width=True, hide_index=True)

                        if "word" in shap_df.columns and "impact" in shap_df.columns:
                            fig, ax = plt.subplots(figsize=(9, 4))

                            colors = ["red" if x < 0 else "green" for x in shap_df["impact"]]

                            ax.bar(
                                shap_df["word"],
                                shap_df["impact"],
                                color=colors
                            )
                            ax.set_xlabel("Word")
                            ax.set_ylabel("Impact")
                            ax.set_title("Top Influential Words")
                            plt.xticks(rotation=25, ha="right")
                            st.pyplot(fig, use_container_width=True)
                    else:
                        st.info("No SHAP word data returned from the backend.")

                    st.markdown("</div>", unsafe_allow_html=True)

                with tab3:
                    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
                    st.json(result)
                    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">View stored reviews, filter data, and visualize model outputs.</div>',
    unsafe_allow_html=True,
)

dash_top = st.columns([0.16, 0.20, 0.20, 0.22, 0.22], gap="medium")
with dash_top[0]:
    refresh = st.button("Refresh Data")
with dash_top[1]:
    filter_option = st.selectbox("Filter", ["All", "Fake", "Real"])
with dash_top[2]:
    graph = st.selectbox(
        "Graph",
        [
            "Bar Chart",
            "Pie Chart",
            "Trust Score",
            "Sentiment",
            "User Activity",
            "Review Length",
            "Reviews Over Time",
        ],
    )
with dash_top[3]:
    search_query = st.text_input("Search Reviews")
with dash_top[4]:
    st.markdown("**Live Status**")
    st.caption(f"Backend: {API_URL}")
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- MODEL STATUS PANEL ----------------
status_res = safe_request("get", "/model_status")
status_data = {}

if status_res is not None:
    try:
        status_data = status_res.json()
    except Exception:
        status_data = {}

st.markdown("### Model Status Panel")
s1, s2, s3, s4 = st.columns(4)

with s1:
    if status_data.get("status") == "healthy":
        st.success("Backend: Online")
    else:
        st.error("Backend: Offline / Unknown")

with s2:
    if status_data.get("model_loaded"):
        st.success("Model: Loaded")
    else:
        st.warning("Model: Unknown")

with s3:
    if status_data.get("vectorizer_loaded"):
        st.success("Vectorizer: Loaded")
    else:
        st.warning("Vectorizer: Unknown")

with s4:
    st.info("API: /predict ready")

# Fetch dashboard data after button click or initial load
res = safe_request("get", "/all_reviews")
if res is not None:
    try:
        data = res.json()
    except Exception:
        data = {"error": "Invalid dashboard data"}

    if isinstance(data, dict) and "error" in data:
        st.error(data["error"])

    elif isinstance(data, list) and len(data) > 0:
        df = pd.DataFrame(data)

        if "created_at" in df.columns:
            df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")

        if filter_option != "All" and "prediction" in df.columns:
            df = df[df["prediction"].astype(str) == filter_option]

        if search_query:
            search_query = search_query.lower()
            df = df[
                df.astype(str)
                .apply(lambda row: row.str.lower().str.contains(search_query).any(), axis=1)
            ]

        s1, s2, s3, s4 = st.columns(4)
        fake_count = int((df["prediction"].astype(str) == "Fake").sum()) if "prediction" in df.columns else 0
        real_count = int((df["prediction"].astype(str) == "Real").sum()) if "prediction" in df.columns else 0
        avg_trust = round(float(df["trust_score"].mean()), 2) if "trust_score" in df.columns and len(df) else 0
        avg_sent = round(float(df["sentiment"].mean()), 2) if "sentiment" in df.columns and len(df) else 0

        with s1:
            render_metric_card("Total Reviews", len(df), "Records shown after filter")
        with s2:
            render_metric_card("Fake Reviews", fake_count, "Detected as suspicious")
        with s3:
            render_metric_card("Real Reviews", real_count, "Detected as reliable")
        with s4:
            render_metric_card("Avg Trust Score", f"{avg_trust}%", "Mean trust across records")

        chart_card = st.columns([0.6, 0.4], gap="large")
        with chart_card[0]:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)

            if graph == "Bar Chart" and "prediction" in df.columns:
                st.bar_chart(df["prediction"].value_counts())

            elif graph == "Pie Chart" and "prediction" in df.columns:
                fig, ax = plt.subplots(figsize=(6, 4))
                df["prediction"].value_counts().plot.pie(autopct="%1.1f%%", ax=ax)
                ax.set_ylabel("")
                ax.set_title("Fake vs Real Distribution")
                st.pyplot(fig, use_container_width=True)

            elif graph == "Trust Score" and "trust_score" in df.columns:
                st.bar_chart(df["trust_score"])

            elif graph == "Sentiment" and "sentiment" in df.columns:
                st.bar_chart(df["sentiment"])

            elif graph == "User Activity" and "user_activity" in df.columns:
                st.bar_chart(df["user_activity"])

            elif graph == "Review Length" and "review_length" in df.columns:
                st.bar_chart(df["review_length"])

            elif graph == "Reviews Over Time" and "created_at" in df.columns:
                temp = df.dropna(subset=["created_at"]).copy()
                if not temp.empty:
                    temp["date"] = temp["created_at"].dt.date
                    daily = temp.groupby("date").size()
                    st.line_chart(daily)
                else:
                    st.info("No valid date values available.")
            else:
                st.info("Selected graph is not available for the current data.")

            st.markdown("</div>", unsafe_allow_html=True)

        with chart_card[1]:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.markdown("**Recent Insights**")
            if len(df) > 0:
                st.write(f"Latest record count: {len(df)}")
                if "prediction" in df.columns:
                    st.write(f"Fake ratio: {fake_count}/{len(df)}")
                    st.write(f"Real ratio: {real_count}/{len(df)}")
                if "username" in df.columns:
                    st.write(f"Unique usernames: {df['username'].nunique()}")
                if "created_at" in df.columns:
                    latest_dt = df["created_at"].max()
                    st.write(f"Latest entry: {latest_dt}")
                if "sentiment" in df.columns:
                    st.write(f"Average sentiment: {avg_sent}")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("### Review Score Breakdown")
        text_score = max(0, min(100, int((sentiment + 1) * 50)))
        activity_score = max(0, 100 - min(activity * 10, 100))
        image_score = 100 if image_used == 1 else 30

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            st.metric("Text Score", f"{text_score}%")
            st.progress(text_score / 100.0)
        with sc2:
            st.metric("Activity Score", f"{activity_score}%")
            st.progress(activity_score / 100.0)
        with sc3:
            st.metric("Image Score", f"{image_score}%")
            st.progress(image_score / 100.0)
        with sc4:
            st.metric("Trust Score", f"{trust if 'trust' in locals() else 0}%")
            st.progress((trust if 'trust' in locals() else 0) / 100.0)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("### Architecture Image")
        if os.path.exists("assets/architecture.png"):
            st.image("assets/architecture.png", use_container_width=True)
        else:
            st.info("architecture.png not found in assets folder.")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("### Confusion Matrix")
        if os.path.exists("assets/confusion_matrix.png"):
            st.image("assets/confusion_matrix.png", use_container_width=True)
        else:
            st.info("confusion_matrix.png not found in assets folder.")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("### Word Cloud")
        if WordCloud is None:
            st.info("wordcloud package is not installed.")
        else:
            text_col = "text" if "text" in df.columns else None
            if text_col and len(df):
                all_text = " ".join(df[text_col].dropna().astype(str).tolist())
                if all_text.strip():
                    wc = WordCloud(width=1200, height=400, background_color="white").generate(all_text)
                    fig, ax = plt.subplots(figsize=(12, 4))
                    ax.imshow(wc, interpolation="bilinear")
                    ax.axis("off")
                    st.pyplot(fig, use_container_width=True)
                else:
                    st.info("No text available for word cloud.")
            else:
                st.info("No review text available for word cloud.")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.markdown("**Stored Reviews Table**")
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download CSV",
            df.to_csv(index=False),
            file_name="reviews.csv",
            mime="text/csv",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown(
            """
            <div class="soft-card" style="text-align:center; padding: 1.5rem;">
                <h4 style="margin-bottom: 0.4rem; color: #0f172a;">No reviews available yet</h4>
                <p style="margin: 0; color: #64748b;">
                    Submit a few reviews first, then click <strong>Refresh Data</strong> to view charts and table results here.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
  

# ---------------- FOOTER ----------------
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    """
    <div class="footer">
        <strong>Multimodal Fake Review Detection</strong> • Developed by <strong>Your Name / Team Name</strong><br>
        Flask • Streamlit • MySQL • scikit-learn
    </div>
    """,
    unsafe_allow_html=True,
)