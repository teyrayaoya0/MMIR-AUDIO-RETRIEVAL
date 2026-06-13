"""
app.py
------
Streamlit user interface for the Audio Information Retrieval System.

Run with:
    streamlit run app.py

The app has three pages / tabs:
    1. 🔍 Retrieve  – select a query, play it, view + play top-10 results
    2. 📊 Evaluate  – run full MAP evaluation and display the report table
    3. ⚙️  Setup     – re-run offline feature extraction if needed

All retrieval is feature-based; no filename/category matching is performed.
"""

import os
import pickle
import time

import numpy as np
import pandas as pd
import streamlit as st

# ── local modules ─────────────────────────────────────────────────────────────
from data_loading       import load_dataset, summarise_dataset
from feature_extraction import offline_extract_all, extract_query_features, FEATURE_CACHE, SCALER_CACHE
from retrieval          import retrieve
from evaluation         import evaluate_all, build_report_table

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Audio IR System",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* card-like containers for retrieved results */
    .result-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .rank-badge {
        background: #89b4fa;
        color: #1e1e2e;
        border-radius: 50%;
        width: 28px;
        height: 28px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        font-size: 13px;
        margin-right: 8px;
    }
    .score-pill {
        background: #a6e3a1;
        color: #1e1e2e;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 12px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────────────────

DATASET_PATH_KEY  = "dataset_path"
DF_KEY            = "df"
FEAT_MATRIX_KEY   = "feature_matrix"
SCALER_KEY        = "scaler"

if DATASET_PATH_KEY not in st.session_state:
    st.session_state[DATASET_PATH_KEY] = "dataset"


# ─────────────────────────────────────────────────────────────────────────────
# Helper: load or compute features (cached across reruns)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_system_state(dataset_path: str, force: bool = False):
    """
    Load the dataset metadata and feature matrix (cached by Streamlit).
    Returns (df, feature_matrix, scaler) or raises on failure.
    """
    df = load_dataset(dataset_path)
    feature_matrix, scaler, df = offline_extract_all(
        df, output_dir=".", force_recompute=force
    )
    return df, feature_matrix, scaler


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🎵 Audio IR System")
    st.markdown("---")

    dataset_path = st.text_input(
        "Dataset root folder",
        value=st.session_state[DATASET_PATH_KEY],
        help="Path to the folder containing one sub-folder per category.",
    )
    st.session_state[DATASET_PATH_KEY] = dataset_path

    load_btn = st.button("Load / Refresh Dataset", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown("**Navigation**")
    page = st.radio(
        "Go to",
        ["🔍 Retrieve", "📊 Evaluate", "⚙️ Setup"],
        label_visibility="collapsed",
    )

# ── attempt to load system state ─────────────────────────────────────────────
system_ready = False

try:
    # clear cache if user clicked the button
    if load_btn:
        get_system_state.clear()

    df, feature_matrix, scaler = get_system_state(dataset_path)
    system_ready = True

except FileNotFoundError as e:
    st.error(f"❌ Dataset not found: {e}")
except ValueError as e:
    st.error(f"❌ {e}")
except Exception as e:
    st.error(f"❌ Unexpected error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 – Retrieve
# ─────────────────────────────────────────────────────────────────────────────

if page == "🔍 Retrieve":
    st.header("🔍 Audio Retrieval")

    if not system_ready:
        st.info("Please set the dataset path in the sidebar and click **Load / Refresh Dataset**.")
        st.stop()

    # ── query selection ───────────────────────────────────────────────────────
    col_sel, col_info = st.columns([2, 1])

    with col_sel:
        # Build display labels:  "category1 / audio1.wav"
        df["display_label"] = df["category"] + " / " + df["filename"]
        label_to_id = dict(zip(df["display_label"], df["file_id"]))

        selected_label = st.selectbox(
            "Select a query audio file",
            options=df["display_label"].tolist(),
        )
        query_id  = label_to_id[selected_label]
        query_row = df[df["file_id"] == query_id].iloc[0]

    with col_info:
        st.metric("Query file",    query_row["filename"])
        st.metric("Category",      query_row["category"])

    # ── play query ────────────────────────────────────────────────────────────
    st.subheader("▶️ Query Audio")
    st.audio(query_row["file_path"])

    # ── retrieve ──────────────────────────────────────────────────────────────
    if st.button("🔍 Retrieve Top-10 Similar Files", type="primary"):
        with st.spinner("Computing cosine similarity …"):
            query_vec = feature_matrix[query_id]
            results   = retrieve(query_vec, feature_matrix, df, query_id, top_k=10)

        st.subheader("📋 Top-10 Retrieved Results")

        # summary table
        display_df = results[["rank", "filename", "category", "similarity"]].copy()
        display_df["similarity"] = display_df["similarity"].map("{:.4f}".format)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("🎧 Play Retrieved Files")

        # render each result as a playable card
        for _, r in results.iterrows():
            file_row = df[df["file_id"] == r["file_id"]].iloc[0]
            with st.container():
                c1, c2, c3 = st.columns([0.5, 3, 2])
                with c1:
                    st.markdown(
                        f"<div class='rank-badge'>{r['rank']}</div>",
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f"**{r['filename']}** &nbsp; "
                        f"<span class='score-pill'>{r['similarity']:.4f}</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Category: {r['category']}")
                with c3:
                    st.audio(file_row["file_path"])
            st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 – Evaluate
# ─────────────────────────────────────────────────────────────────────────────

elif page == "📊 Evaluate":
    st.header("📊 MAP Evaluation")

    if not system_ready:
        st.info("Please load the dataset first.")
        st.stop()

    st.info(
        "This runs retrieval for every file in the dataset and computes "
        "Mean Average Precision (MAP).  With 100 files it takes ~ 15–30 seconds."
    )

    if st.button("▶️ Run Evaluation", type="primary"):
        with st.spinner("Evaluating all 100 queries …"):
            t0 = time.time()
            ap_df, category_df, map_score = evaluate_all(feature_matrix, df)
            elapsed = time.time() - t0

        # ── MAP metric banner ─────────────────────────────────────────────────
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAP", f"{map_score:.4f}")
        m2.metric("MAP (%)", f"{map_score*100:.2f} %")
        m3.metric("Evaluation time", f"{elapsed:.1f} s")

        # pass/fail indicator
        target = 0.80
        if map_score >= target:
            st.success(f"✅ Target MAP ≥ {target*100:.0f}% achieved!")
        else:
            st.warning(f"⚠️ MAP is below the {target*100:.0f}% target. "
                       "Consider tuning features or feature weights.")

        st.markdown("---")

        # ── per-category bar chart ────────────────────────────────────────────
        st.subheader("Average Precision per Category")
        chart_data = category_df.set_index("category")["Avg_AP"]
        st.bar_chart(chart_data)

        # ── per-category table ────────────────────────────────────────────────
        st.dataframe(
            category_df.style.format({"Avg_AP": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")

        # ── per-query AP table ────────────────────────────────────────────────
        st.subheader("Per-Query Average Precision")
        ap_display = ap_df[["filename", "category", "AP"]].copy()
        ap_display["AP"] = ap_display["AP"].map("{:.4f}".format)
        st.dataframe(ap_display, use_container_width=True, hide_index=False)

        # ── plain-text report ─────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("📄 Report Table (copy for your assignment)")
        report_text = build_report_table(ap_df, category_df, map_score)
        st.code(report_text, language="text")

        # ── download CSV ──────────────────────────────────────────────────────
        csv = ap_df.to_csv(index=False)
        st.download_button(
            label="⬇️ Download AP results as CSV",
            data=csv,
            file_name="ap_results.csv",
            mime="text/csv",
        )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 – Setup
# ─────────────────────────────────────────────────────────────────────────────

elif page == "⚙️ Setup":
    st.header("⚙️ System Setup")

    st.markdown("""
    ### How it works
    1. Place your audio files under a `dataset/` folder structured as:
       ```
       dataset/
         category1/  audio1.wav … audio10.wav
         category2/  audio1.wav … audio10.wav
         …
         category10/ audio1.wav … audio10.wav
       ```
    2. Set the **Dataset root folder** in the sidebar to `dataset` (or any path).
    3. Click **Load / Refresh Dataset**.  Features are extracted once and cached
       in `features.pkl` and `scaler.pkl`.
    4. Switch to **🔍 Retrieve** to query or **📊 Evaluate** to measure MAP.
    """)

    st.markdown("---")

    # ── cache status ──────────────────────────────────────────────────────────
    st.subheader("Cache Status")
    feat_exists   = os.path.exists(FEATURE_CACHE)
    scaler_exists = os.path.exists(SCALER_CACHE)

    col1, col2 = st.columns(2)
    col1.metric("features.pkl",  "✅ Exists" if feat_exists   else "❌ Missing")
    col2.metric("scaler.pkl",    "✅ Exists" if scaler_exists else "❌ Missing")

    if st.button("🔄 Force Re-extract Features (clears cache)", type="secondary"):
        for f in [FEATURE_CACHE, SCALER_CACHE]:
            if os.path.exists(f):
                os.remove(f)
        get_system_state.clear()
        st.success("Cache cleared. Reload the dataset to re-extract.")

    st.markdown("---")

    # ── dataset overview ──────────────────────────────────────────────────────
    if system_ready:
        st.subheader("Dataset Overview")
        summary = (
            df.groupby("category")
              .size()
              .reset_index(name="File count")
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.info(f"Total: {len(df)} files across {df['category'].nunique()} categories.")
    else:
        st.info("Load the dataset to see the overview.")

    st.markdown("---")
    st.subheader("Dependencies")
    st.code(
        "pip install streamlit librosa scikit-learn pandas numpy soundfile",
        language="bash",
    )
