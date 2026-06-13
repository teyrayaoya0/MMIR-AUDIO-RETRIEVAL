"""
retrieval.py
------------
Implements the Online Retrieval pipeline.

Given a query feature vector, this module computes cosine similarity against
every vector in the pre-built feature matrix and returns the top-K most similar
files, **excluding the query file itself**.

Why cosine similarity?
-----------------------
Cosine similarity measures the angle between two vectors rather than their
Euclidean distance.  Because our feature vectors have already been z-score
normalised, cosine similarity is a robust choice:

    sim(q, d) = (q · d) / (||q|| × ||d||)

Values range from -1 (opposite) to +1 (identical).  For normalised audio
features in practice the range is roughly [0, 1].
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def retrieve(
    query_vector: np.ndarray,
    feature_matrix: np.ndarray,
    df: pd.DataFrame,
    query_file_id: int,
    top_k: int = 10,
) -> pd.DataFrame:
    """
    Retrieve the top-K most similar audio files for a given query vector.

    Parameters
    ----------
    query_vector   : np.ndarray   – 1-D normalised feature vector of the query
    feature_matrix : np.ndarray   – (N, D) matrix of all dataset feature vectors
    df             : pd.DataFrame – from data_loading.load_dataset()
    query_file_id  : int          – file_id of the query (excluded from results)
    top_k          : int          – number of results to return (default 10)

    Returns
    -------
    pd.DataFrame with columns:
        rank         – 1-based retrieval rank
        file_id      – unique index of the retrieved file
        filename     – base filename
        category     – folder name  (used only for display / evaluation)
        similarity   – cosine similarity score ∈ [-1, 1]
    """
    # cosine_similarity expects 2-D arrays
    query_2d = query_vector.reshape(1, -1)          # (1, D)
    scores   = cosine_similarity(query_2d, feature_matrix).flatten()  # (N,)

    # build a results frame aligned with df
    results = df.copy()
    results["similarity"] = scores

    # exclude the query file itself
    results = results[results["file_id"] != query_file_id]

    # sort descending by similarity, take top K
    results = (
        results
        .sort_values("similarity", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )

    results.index += 1                 # 1-based rank
    results.index.name = "rank"
    results = results.reset_index()

    return results[["rank", "file_id", "filename", "category", "similarity"]]


def retrieve_by_file_id(
    query_file_id: int,
    feature_matrix: np.ndarray,
    df: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    """
    Convenience wrapper: look up the stored feature vector for a given
    file_id and call retrieve().

    Parameters
    ----------
    query_file_id  : int
    feature_matrix : np.ndarray
    df             : pd.DataFrame
    top_k          : int

    Returns
    -------
    pd.DataFrame  – same format as retrieve()
    """
    query_vector = feature_matrix[query_file_id]
    return retrieve(query_vector, feature_matrix, df, query_file_id, top_k)


def format_results_table(results: pd.DataFrame, query_row: pd.Series) -> str:
    """
    Pretty-print the retrieval results to a console-friendly string.

    Parameters
    ----------
    results   : pd.DataFrame  – output of retrieve()
    query_row : pd.Series     – the row from df that corresponds to the query

    Returns
    -------
    str
    """
    header = (
        f"\nQuery file : {query_row['filename']}\n"
        f"Category   : {query_row['category']}\n"
        f"{'─' * 62}\n"
        f"{'Rank':<6} {'Filename':<25} {'Category':<15} {'Similarity':>10}\n"
        f"{'─' * 62}"
    )
    rows = []
    for _, r in results.iterrows():
        rows.append(
            f"{r['rank']:<6} {r['filename']:<25} {r['category']:<15} "
            f"{r['similarity']:>10.4f}"
        )
    return header + "\n" + "\n".join(rows) + "\n" + "─" * 62
