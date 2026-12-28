from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "zom_rev_with_sentiment.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


def main():
    # Load the dataset
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["review", "sentiment"])
    df["review"] = df["review"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[df["review"] != ""]

    print(f"Total reviews: {len(df):,}")
    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        df["review"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"]
    )

    # TF-IDF converts review text into numerical features.
    # Logistic Regression learns to classify the sentiment.
    sentiment_model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    print("\nTraining sentiment model...")
    sentiment_model.fit(X_train, y_train)
    predictions = sentiment_model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"\nTest accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions))

    # Group similar reviews using TF-IDF and K-Means.
    print("Training review clustering model...")
    cluster_vectorizer = TfidfVectorizer(max_features=15000, stop_words="english")
    review_vectors = cluster_vectorizer.fit_transform(df["review"])

    cluster_count = 6
    cluster_model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    df["cluster"] = cluster_model.fit_predict(review_vectors)

    # Find the most important words in each cluster.
    terms = cluster_vectorizer.get_feature_names_out()
    cluster_keywords = {}
    for cluster_id, center in enumerate(cluster_model.cluster_centers_):
        top_words = np.argsort(center)[-10:][::-1]
        cluster_keywords[str(cluster_id)] = [terms[i] for i in top_words]

    # Save trained models and results.
    joblib.dump(sentiment_model, MODEL_DIR / "sentiment_pipeline.joblib")
    joblib.dump(cluster_model, MODEL_DIR / "cluster_model.joblib")
    joblib.dump(cluster_vectorizer, MODEL_DIR / "cluster_vectorizer.joblib")

    df.to_csv(MODEL_DIR / "reviews_with_clusters.csv", index=False)

    metrics = {
        "test_accuracy": float(accuracy),
        "total_reviews": int(len(df)),
        "cluster_count": cluster_count,
        "sentiment_counts": df["sentiment"].value_counts().to_dict(),
        "cluster_counts": df["cluster"].value_counts().sort_index().to_dict()
    }

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with open(MODEL_DIR / "cluster_keywords.json", "w", encoding="utf-8") as file:
        json.dump(cluster_keywords, file, indent=2)

    print("\nTraining completed. Models saved in the models folder.")


if __name__ == "__main__":
    main()
