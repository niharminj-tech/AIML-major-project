from pathlib import Path
import json
import re

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "zom_rev_with_sentiment.csv"
MODEL_DIR = BASE_DIR / "models"
SENTIMENT_MODEL = MODEL_DIR / "sentiment_pipeline.joblib"
CLUSTER_MODEL = MODEL_DIR / "cluster_model.joblib"
CLUSTER_VECTORIZER = MODEL_DIR / "cluster_vectorizer.joblib"
CLUSTERED_DATA = MODEL_DIR / "reviews_with_clusters.csv"
KEYWORDS_PATH = MODEL_DIR / "cluster_keywords.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
LABELS = ["bad", "neutral", "good"]

st.set_page_config(page_title="Food Review Sentiment & Preference Analysis", page_icon="🍽️", layout="wide")
st.title("🍽️ Food Review Sentiment & Preference Analysis System")
st.caption("NLP • TF-IDF • Sentiment Classification • Review Clustering • Preference & Complaint Discovery")

@st.cache_data
def load_reviews():
    path = CLUSTERED_DATA if CLUSTERED_DATA.exists() else DATA_PATH
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "review" not in df.columns:
        return pd.DataFrame()
    df["review"] = df["review"].fillna("").astype(str)
    if "sentiment" in df.columns:
        df["sentiment"] = df["sentiment"].astype(str).str.lower()
    return df[df["review"].str.strip().ne("")].copy()

@st.cache_resource
def load_models():
    if not all(p.exists() for p in [SENTIMENT_MODEL, CLUSTER_MODEL, CLUSTER_VECTORIZER]):
        return None
    return (
        joblib.load(SENTIMENT_MODEL),
        joblib.load(CLUSTER_MODEL),
        joblib.load(CLUSTER_VECTORIZER)
    )

def aspect_summary(data):
    # Transparent keyword-based aspect tagging; one review can mention multiple aspects.
    aspects = {
        "Food taste & quality": ["taste", "flavour", "flavor", "delicious", "tasty", "bland", "quality", "fresh", "stale", "overcooked"],
        "Price & value": ["price", "expensive", "overpriced", "cheap", "value", "cost", "worth", "affordable"],
        "Service & staff": ["service", "staff", "waiter", "rude", "polite", "behaviour", "behavior", "order", "waiting"],
        "Hygiene & cleanliness": ["hygiene", "clean", "dirty", "cleanliness", "sanitary", "smell"],
        "Delivery & packaging": ["delivery", "delivered", "packaging", "packed", "late", "cold"],
        "Ambience & seating": ["ambience", "atmosphere", "seating", "crowded", "noise", "interior", "space"],
        "Portion size": ["portion", "quantity", "serving", "size", "small", "large"]
    }
    rows = []
    for name, words in aspects.items():
        pattern = r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b"
        mask = data["review"].str.lower().str.contains(pattern, regex=True, na=False)
        subset = data.loc[mask]
        if len(subset):
            rows.append({
                "Aspect": name,
                "Reviews mentioning aspect": int(len(subset)),
                "Negative": int((subset.get("sentiment", pd.Series(index=subset.index, dtype=str)) == "bad").sum()),
                "Positive": int((subset.get("sentiment", pd.Series(index=subset.index, dtype=str)) == "good").sum())
            })
    return pd.DataFrame(rows).sort_values("Reviews mentioning aspect", ascending=False) if rows else pd.DataFrame()

df = load_reviews()
models = load_models()

if df.empty:
    st.error("Dataset not found. Put the CSV in data/zom_rev_with_sentiment.csv.")
    st.stop()
if models is None:
    st.warning("ML models have not been trained yet. Run the training command shown below.")
    st.code("python train_model.py\npython -m streamlit run app.py", language="bash")
    st.stop()

sentiment_model, cluster_model, cluster_vectorizer = models
if "cluster" not in df.columns:
    df["cluster"] = cluster_model.predict(cluster_vectorizer.transform(df["review"]))

counts = df["sentiment"].value_counts() if "sentiment" in df.columns else pd.Series(dtype=int)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total reviews", f"{len(df):,}")
m2.metric("Positive reviews", f"{int(counts.get('good', 0)):,}")
m3.metric("Negative reviews", f"{int(counts.get('bad', 0)):,}")
m4.metric("Review clusters", f"{int(df['cluster'].nunique()):,}")

tabs = st.tabs(["📊 Dashboard", "🔍 Sentiment Analyzer", "🧩 Review Clusters", "❤️ Preferences & Complaints", "📁 Batch Analysis", "🗂️ Reviews"])

with tabs[0]:
    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment distribution")
        if not counts.empty:
            fig, ax = plt.subplots()
            ax.bar(["Bad", "Neutral", "Good"], [counts.get(x, 0) for x in LABELS])
            ax.set_ylabel("Number of reviews")
            ax.grid(axis="y", alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)
    with right:
        st.subheader("Rating distribution")
        if "rating" in df.columns:
            ratings = pd.to_numeric(df["rating"], errors="coerce").dropna()
            if not ratings.empty:
                fig, ax = plt.subplots()
                ratings.value_counts().sort_index().plot(kind="bar", ax=ax)
                ax.set_xlabel("Rating")
                ax.set_ylabel("Reviews")
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.info("No rating column available.")
    st.subheader("Cluster sizes")
    st.bar_chart(df["cluster"].value_counts().sort_index())
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.metric("Sentiment model test accuracy", f"{metrics.get('test_accuracy', 0):.1%}")
        st.caption("Accuracy is measured on a held-out test split. See models/metrics.json for class-wise metrics.")

with tabs[1]:
    review = st.text_area("Enter a food or restaurant review", height=140,
                          placeholder="The food was delicious, but the service was slow.")
    if st.button("Analyze review", type="primary"):
        if not review.strip():
            st.warning("Please enter a review.")
        else:
            prediction = sentiment_model.predict([review])[0]
            probabilities = sentiment_model.predict_proba([review])[0]
            classes = sentiment_model.named_steps["classifier"].classes_
            if prediction == "good":
                st.success("Predicted sentiment: POSITIVE 😊")
            elif prediction == "bad":
                st.error("Predicted sentiment: NEGATIVE 😞")
            else:
                st.info("Predicted sentiment: NEUTRAL 😐")
            st.dataframe(pd.DataFrame({"Sentiment": classes, "Probability": probabilities}).sort_values("Probability", ascending=False),
                         hide_index=True, use_container_width=True)
            cluster_id = int(cluster_model.predict(cluster_vectorizer.transform([review]))[0])
            st.write(f"Related review group: **Cluster {cluster_id}**")
            if KEYWORDS_PATH.exists():
                keywords = json.loads(KEYWORDS_PATH.read_text(encoding="utf-8"))
                st.write("Common themes in this cluster:", ", ".join(keywords.get(str(cluster_id), [])))

with tabs[2]:
    st.subheader("Discover groups of similar reviews")
    if KEYWORDS_PATH.exists():
        keywords = json.loads(KEYWORDS_PATH.read_text(encoding="utf-8"))
        summary = df.groupby("cluster").agg(
            Reviews=("review", "size"),
            Positive=("sentiment", lambda x: int((x == "good").sum())) if "sentiment" in df else ("review", "size"),
            Negative=("sentiment", lambda x: int((x == "bad").sum())) if "sentiment" in df else ("review", "size")
        ).reset_index()
        summary["Common terms"] = summary["cluster"].astype(str).map(
            lambda x: ", ".join(keywords.get(x, [])[:8])
        )
        st.dataframe(summary, hide_index=True, use_container_width=True)
        selected = st.selectbox("Explore a cluster", sorted(df["cluster"].unique()))
        st.dataframe(df.loc[df["cluster"] == selected, ["review"] + (["sentiment"] if "sentiment" in df else [])].head(100),
                     use_container_width=True)
    else:
        st.info("Cluster keywords will appear after training.")

with tabs[3]:
    st.subheader("What customers like and what they complain about")
    aspects = aspect_summary(df)
    if not aspects.empty:
        st.dataframe(aspects, hide_index=True, use_container_width=True)
        st.caption("Aspect detection uses transparent keyword matching. A review may be counted under multiple aspects.")
        left, right = st.columns(2)
        with left:
            st.write("Most discussed aspects")
            st.bar_chart(aspects.set_index("Aspect")["Reviews mentioning aspect"])
        with right:
            st.write("Negative mentions by aspect")
            st.bar_chart(aspects.set_index("Aspect")["Negative"])
        st.markdown("**Common preferences** are aspects with many positive mentions. **Common complaints** are aspects with many negative mentions.")
    else:
        st.info("No aspect keywords were found in the current reviews.")

with tabs[4]:
    st.write("Upload a CSV containing a `review`, `text`, or `comment` column.")
    uploaded = st.file_uploader("Upload review CSV", type=["csv"])
    if uploaded:
        batch = pd.read_csv(uploaded)
        batch.columns = [str(c).strip().lower() for c in batch.columns]
        if "review" not in batch.columns:
            candidates = [c for c in batch.columns if c in ["text", "comment", "reviews"]]
            if candidates:
                batch.rename(columns={candidates[0]: "review"}, inplace=True)
        if "review" not in batch.columns:
            st.error("CSV must contain a review/text/comment column.")
        else:
            batch["review"] = batch["review"].fillna("").astype(str)
            batch = batch[batch["review"].str.strip().ne("")].copy()
            batch["predicted_sentiment"] = sentiment_model.predict(batch["review"])
            batch["cluster"] = cluster_model.predict(cluster_vectorizer.transform(batch["review"]))
            batch["confidence"] = sentiment_model.predict_proba(batch["review"]).max(axis=1).round(4)
            st.dataframe(batch, use_container_width=True)
            st.download_button("Download analyzed reviews", batch.to_csv(index=False).encode("utf-8"),
                               "analyzed_food_reviews.csv", "text/csv")

with tabs[5]:
    labels = st.multiselect("Filter sentiment", LABELS, default=LABELS)
    cluster_options = sorted(df["cluster"].unique())
    selected_clusters = st.multiselect("Filter clusters", cluster_options, default=cluster_options)
    search = st.text_input("Search review text")
    filtered = df.copy()
    if "sentiment" in filtered:
        filtered = filtered[filtered["sentiment"].isin(labels)]
    filtered = filtered[filtered["cluster"].isin(selected_clusters)]
    if search:
        filtered = filtered[filtered["review"].str.contains(re.escape(search), case=False, na=False)]
    st.write(f"{len(filtered):,} matching reviews")
    st.dataframe(filtered.head(2000), use_container_width=True)
    st.download_button("Download filtered reviews", filtered.to_csv(index=False).encode("utf-8"),
                       "filtered_food_reviews.csv", "text/csv")

st.caption("Educational analysis. Model predictions, clusters, and keyword-based aspects are estimates and should be interpreted with the original reviews.")
