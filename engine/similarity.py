"""TF-IDF + Cosine Similarity pairwise comparison and ranking."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.preprocessor import SubmissionRecord

RANKED_COLUMNS = [
    "Pair",
    "Student A",
    "Student B",
    "File A",
    "File B",
    "Similarity (%)",
    "Overlap Level",
    "Words A",
    "Words B",
]


def _classify_overlap(score_pct: float, high_threshold: float) -> str:
    if score_pct >= high_threshold:
        return "High Overlap"
    if score_pct >= 40.0:
        return "Moderate Overlap"
    return "Low Overlap"


def compute_similarity_pairs(
    submissions: list[SubmissionRecord],
    high_threshold: float = 70.0,
) -> pd.DataFrame:
    """Compare every eligible pair using TF-IDF + Cosine Similarity and rank descending."""
    eligible = [s for s in submissions if s.is_eligible]
    if len(eligible) < 2:
        return pd.DataFrame(columns=RANKED_COLUMNS)

    corpus = [s.normalized_text for s in eligible]

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            lowercase=True,
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        # Fallback if documents only contain stop words
        vectorizer = TfidfVectorizer(lowercase=True)
        tfidf_matrix = vectorizer.fit_transform(corpus)

    sim_matrix = cosine_similarity(tfidf_matrix)

    rows: list[dict] = []
    n = len(eligible)
    for i in range(n):
        for j in range(i + 1, n):
            raw_score = float(sim_matrix[i, j])
            clamped = max(0.0, min(1.0, raw_score))
            score_pct = round(clamped * 100.0, 1)
            sub_a = eligible[i]
            sub_b = eligible[j]
            rows.append(
                {
                    "Pair": f"{sub_a.student_name} vs {sub_b.student_name}",
                    "Student A": sub_a.student_name,
                    "Student B": sub_b.student_name,
                    "File A": sub_a.filename,
                    "File B": sub_b.filename,
                    "Similarity (%)": score_pct,
                    "Overlap Level": _classify_overlap(score_pct, high_threshold),
                    "Words A": sub_a.word_count,
                    "Words B": sub_b.word_count,
                }
            )

    df = pd.DataFrame(rows, columns=RANKED_COLUMNS)
    df = df.sort_values(
        by=["Similarity (%)", "Student A", "Student B"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return df
