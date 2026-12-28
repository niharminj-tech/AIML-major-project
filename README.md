# Food Review Sentiment & Preference Analysis System

Simplified version of the Streamlit project. It uses TF-IDF + Logistic Regression for sentiment classification and TF-IDF + K-Means for review clustering, with keyword-based preference and complaint analysis.

## Features
- Basic text cleanup and TF-IDF feature extraction
- Three-class sentiment classification: good, bad, neutral
- Held-out test evaluation and class-wise classification report
- Unsupervised review clustering with TF-IDF + K-Means
- Top terms for each cluster to help interpret common review themes
- Preference and complaint discovery across aspects such as taste, price, service, hygiene, delivery, ambience, and portion size
- Single-review prediction and batch CSV analysis
- Streamlit dashboard, filters, and CSV downloads

## Project structure
```text
Food_Review_Sentiment_Preference_Analysis_Enhanced/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── zom_rev_with_sentiment.csv
└── models/                 # generated after training
    ├── sentiment_pipeline.joblib
    ├── cluster_vectorizer.joblib
    ├── cluster_model.joblib
    ├── cluster_keywords.json
    ├── reviews_with_clusters.csv
    └── metrics.json
```

## Run on Windows
Open PowerShell in this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Open the local URL shown by Streamlit (usually http://localhost:8501).

## Important methodology notes
1. Sentiment classification is supervised: the dataset's existing sentiment labels are used for training and a stratified 80:20 test split is used for evaluation.
2. Review clustering is unsupervised: TF-IDF vectors are grouped with K-Means. Cluster IDs are arbitrary; interpret them using their top terms and example reviews.
3. Preference/complaint analysis currently uses an explicit aspect keyword dictionary. It is explainable and easy to present, but it is not a deep aspect-based sentiment model. One review can mention multiple aspects.
4. Accuracy is printed from the held-out test set and saved in `models/metrics.json`; do not claim a performance score until training has completed on your machine.
