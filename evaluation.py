"""
evaluation.py
-------------
Implements the batch evaluation pipeline:

    For every file in the dataset (used as a query):
        1. Retrieve top-10 results using feature-based cosine similarity.
        2. Mark each retrieved file as relevant (same category) or not.
        3. Compute Average Precision (AP) for this query.
    Aggregate to Mean Average Precision (MAP).

Why Average Precision (AP)?
----------------------------
AP rewards systems that rank relevant items HIGH in the list.  It is the area
under the precision-recall curve for a single query:

    AP = (1 / R)  Σ_{k=1}^{K}  P(k) × rel(k)

where
    R      = total number of relevant items in the dataset for this query
             (all files in the same category, EXCLUDING the query itself → 9)
    P(k)   = precision at rank k  =  (# relevant items in top-k) / k
    rel(k) = 1 if the item at rank k is relevant, 0 otherwise
    K      = 10 (top-K retrieved)

MAP = mean of all AP values over all queries.

Important: relevance is determined ONLY by category membership.  The category
label is never used during retrieval itself.
"""

import numpy as np
import pandas as pd

from retrieval import retrieve_by_file_id


# ── per-query AP ──────────────────────────────────────────────────────────────

def average_precision(
    retrieved_categories: list,
    query_category: str,
    total_relevant: int,
) -> float:
    """
    Compute AP for a single query.

    Parameters
    ----------
    retrieved_categories : list of str
        Category label of each retrieved item, in rank order (rank 1 first).
    query_category       : str
        Category of the query file.
    total_relevant       : int
        Total number of relevant items in the database (excluding query itself).
        For a 100-file / 10-category dataset this is always 9.

    Returns
    -------
    float  AP ∈ [0, 1]
    """
    if total_relevant == 0:
        return 0.0

    hits       = 0      # cumulative relevant retrieved so far
    precision_sum = 0.0

    for k, cat in enumerate(retrieved_categories, start=1):
        if cat == query_category:
            hits += 1
            precision_sum += hits / k   # P(k)

    return precision_sum / total_relevant


# ── full evaluation loop ──────────────────────────────────────────────────────

def evaluate_all(
    feature_matrix: np.ndarray,
    df: pd.DataFrame,
    top_k: int = 10,
) -> tuple:
    """
    Run the complete batch evaluation over all files.

    Parameters
    ----------
    feature_matrix : np.ndarray  – normalised feature matrix (N, D)
    df             : pd.DataFrame
    top_k          : int         – number of results per query (default 10)

    Returns
    -------
    (ap_df, category_df, map_score)

    ap_df        : pd.DataFrame  – per-query AP  (one row per file)
    category_df  : pd.DataFrame  – average AP per category
    map_score    : float         – overall MAP
    """
    # pre-compute: how many relevant items exist per category in the dataset
    cat_counts = df["category"].value_counts().to_dict()

    ap_records = []

    for _, row in df.iterrows():
        query_id  = row["file_id"]
        query_cat = row["category"]

        # total relevant = all same-category files minus the query itself
        total_relevant = cat_counts.get(query_cat, 1) - 1

        # retrieve top-K (query excluded internally)
        results = retrieve_by_file_id(query_id, feature_matrix, df, top_k)

        retrieved_cats = results["category"].tolist()
        ap = average_precision(retrieved_cats, query_cat, total_relevant)

        ap_records.append({
            "file_id":  query_id,
            "filename": row["filename"],
            "category": query_cat,
            "AP":       ap,
        })

    ap_df = pd.DataFrame(ap_records)

    # per-category summary
    category_df = (
        ap_df.groupby("category")["AP"]
             .mean()
             .reset_index()
             .rename(columns={"AP": "Avg_AP"})
             .sort_values("category")
    )
    category_df["Avg_AP"] = category_df["Avg_AP"].round(4)

    map_score = float(ap_df["AP"].mean())

    return ap_df, category_df, map_score


# ── report table ──────────────────────────────────────────────────────────────

def build_report_table(
    ap_df: pd.DataFrame,
    category_df: pd.DataFrame,
    map_score: float,
) -> str:
    """
    Build a formatted plain-text table suitable for inclusion in an academic
    report (can also be copy-pasted into LaTeX or Word).

    Parameters
    ----------
    ap_df       : pd.DataFrame  – per-query AP
    category_df : pd.DataFrame  – per-category average AP
    map_score   : float

    Returns
    -------
    str  – multi-line table string
    """
    sep = "═" * 72

    # ── per-query table ───────────────────────────────────────────────────────
    lines = [
        sep,
        "TABLE 1 – Average Precision (AP) per Query",
        sep,
        f"{'#':<6} {'File':<28} {'Category':<18} {'AP':>8}",
        "─" * 72,
    ]
    for i, row in ap_df.iterrows():
        lines.append(
            f"{i+1:<6} {row['filename']:<28} {row['category']:<18} {row['AP']:>8.4f}"
        )

    lines += [
        "─" * 72,
        "",
        sep,
        "TABLE 2 – Average Precision per Category",
        sep,
        f"{'Category':<25} {'Avg AP':>10}",
        "─" * 40,
    ]
    for _, row in category_df.iterrows():
        lines.append(f"{row['category']:<25} {row['Avg_AP']:>10.4f}")

    lines += [
        "─" * 40,
        "",
        sep,
        f"  MEAN AVERAGE PRECISION (MAP) = {map_score:.4f}  ({map_score*100:.2f} %)",
        sep,
    ]
    return "\n".join(lines)


def print_evaluation_report(
    feature_matrix: np.ndarray,
    df: pd.DataFrame,
    top_k: int = 10,
) -> tuple:
    """
    Run evaluation and print the full report to stdout.

    Returns (ap_df, category_df, map_score) for programmatic use.
    """
    print("\n[evaluation] Running batch evaluation …  (this may take a minute)\n")
    ap_df, category_df, map_score = evaluate_all(feature_matrix, df, top_k)
    report = build_report_table(ap_df, category_df, map_score)
    print(report)
    return ap_df, category_df, map_score
