# Audio Information Retrieval System
## Technical Report & Methodology

---

## 1. System Architecture

```
╔══════════════════════════════════════════════════════════════════════════╗
║                    AUDIO INFORMATION RETRIEVAL SYSTEM                   ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  ┌─────────────────────────────────────────────────────────────────┐    ║
║  │                    OFFLINE PROCESSING PIPELINE                  │    ║
║  │                                                                 │    ║
║  │  ┌──────────┐    ┌──────────────┐    ┌─────────────────────┐   │    ║
║  │  │ Dataset  │───▶│ Preprocessing│───▶│  Feature Extraction │   │    ║
║  │  │ Loader   │    │  - Resample  │    │  - MFCC (40 coeff.) │   │    ║
║  │  │          │    │  - Mono mix  │    │  - MFCC Δ, ΔΔ       │   │    ║
║  │  │data_     │    │  - Normalize │    │  - Chroma (12)      │   │    ║
║  │  │loading.py│    │              │    │  - Spec. Contrast(7)│   │    ║
║  │  └──────────┘    └──────────────┘    │  - Spec. Centroid   │   │    ║
║  │                                      │  - ZCR              │   │    ║
║  │                                      │  - RMS Energy       │   │    ║
║  │                                      └──────────┬──────────┘   │    ║
║  │                                                 │               │    ║
║  │                                      ┌──────────▼──────────┐   │    ║
║  │                                      │  Z-Score Normalise  │   │    ║
║  │                                      │  (StandardScaler)   │   │    ║
║  │                                      └──────────┬──────────┘   │    ║
║  │                                                 │               │    ║
║  │                                      ┌──────────▼──────────┐   │    ║
║  │                                      │  Feature Store      │   │    ║
║  │                                      │  features.pkl (N×D) │   │    ║
║  │                                      │  scaler.pkl         │   │    ║
║  │                                      └─────────────────────┘   │    ║
║  └─────────────────────────────────────────────────────────────────┘    ║
║                                                                          ║
║  ┌─────────────────────────────────────────────────────────────────┐    ║
║  │                     ONLINE RETRIEVAL PIPELINE                   │    ║
║  │                                                                 │    ║
║  │  ┌────────────┐   ┌───────────────┐   ┌───────────────────┐   │    ║
║  │  │ Query File │──▶│ Feature Extr. │──▶│ Cosine Similarity │   │    ║
║  │  │ (selected  │   │ + Normalize   │   │ vs. all N vectors │   │    ║
║  │  │  by user)  │   │ (same scaler) │   └────────┬──────────┘   │    ║
║  │  └────────────┘   └───────────────┘            │               │    ║
║  │                                      ┌──────────▼──────────┐   │    ║
║  │                                      │  Sort Descending    │   │    ║
║  │                                      │  Exclude Query Self │   │    ║
║  │                                      │  Return Top-10      │   │    ║
║  │                                      └─────────────────────┘   │    ║
║  └─────────────────────────────────────────────────────────────────┘    ║
║                                                                          ║
║  ┌─────────────────────────────────────────────────────────────────┐    ║
║  │                       EVALUATION PIPELINE                       │    ║
║  │                                                                 │    ║
║  │  For each of 100 files (as query):                              │    ║
║  │    Online Retrieval → Mark Relevant (same category) →           │    ║
║  │    Compute AP → Aggregate → MAP                                 │    ║
║  └─────────────────────────────────────────────────────────────────┘    ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝
```

---

## 2. Methodology

### 2.1 Problem Formulation

Given a dataset of 100 audio files spanning 10 categories (10 files each),
the system must retrieve the 10 most acoustically similar files to any query,
using **only numerical feature representations** — never filenames, folder names,
or category labels during retrieval.

Relevance is defined as: a retrieved file is relevant if it belongs to the same
category as the query. This definition is used **exclusively during evaluation**.

---

### 2.2 Offline Processing

#### Step 1 — Audio Loading & Preprocessing

Every audio file is loaded via **librosa** and processed as follows:

| Operation        | Detail                                         | Reason                                           |
|------------------|------------------------------------------------|--------------------------------------------------|
| Resampling       | All files → 22 050 Hz                          | Ensures identical frequency resolution for all  |
| Mono conversion  | Stereo channels averaged                       | Removes channel-dependent variation              |
| Peak normalisation | Waveform scaled to [-1, +1]                  | Makes amplitude comparable across recordings    |

#### Step 2 — Feature Extraction

Six descriptor families are extracted; each is summarised as **[mean, std]**
across all time frames, yielding a single flat vector of **284 dimensions**.

| Descriptor             | Dim (×2) | What it captures                               |
|------------------------|----------|------------------------------------------------|
| MFCC (40 coeff.)       | 80       | Spectral envelope / timbre                     |
| MFCC Δ (1st order)     | 80       | How timbre changes over time                   |
| MFCC ΔΔ (2nd order)    | 80       | Acceleration of timbral change                 |
| Chroma (12 pitch cls.) | 24       | Harmonic / pitch-class content                 |
| Spectral Contrast (7)  | 14       | Loudness difference between peaks and valleys  |
| Spectral Centroid      | 2        | Brightness / sharpness                         |
| Zero-Crossing Rate     | 2        | Noisiness / percussiveness                     |
| RMS Energy             | 2        | Overall loudness                               |
| **Total**              | **284**  |                                                |

The motivation for including MFCC deltas is that the **temporal dynamics**
of a sound are as discriminative as the instantaneous spectrum. For example,
speech and music may have similar average MFCC values but very different delta
patterns.

#### Step 3 — Global Z-Score Normalisation

After raw extraction the feature matrix is normalised column-wise:

```
x_normalised = (x - μ) / σ
```

where μ and σ are the mean and standard deviation of each feature dimension
computed **across the entire dataset**. This ensures that high-variance features
(e.g. spectral centroid in Hz) do not dominate the similarity calculation over
low-variance features (e.g. ZCR).

The fitted `StandardScaler` is serialised to `scaler.pkl` and reused at query
time so that every query vector is projected into the same normalised space.

---

### 2.3 Online Retrieval

#### Similarity Measure — Cosine Similarity

For a query vector **q** and a database vector **d**:

```
         q · d
sim = ─────────────
       ‖q‖ · ‖d‖
```

Cosine similarity measures the **angle** between vectors, ignoring magnitude.
This makes it robust to minor recording-level differences (e.g. slightly louder
or softer files) that survive normalisation.

scikit-learn's `cosine_similarity(q, D)` computes this efficiently in one
matrix operation, yielding N similarity scores.

#### Ranking

1. All N scores are computed simultaneously.
2. The query file itself is removed (sim = 1.0 with itself by definition).
3. Scores are sorted in descending order.
4. The top-10 entries are returned with rank, filename, category, and score.

---

### 2.4 Evaluation — Mean Average Precision (MAP)

#### Average Precision (AP) for a Single Query

```
       1    K
AP = ─────  Σ  P(k) × rel(k)
       R   k=1

where
    R    = number of relevant files in the database (excluding the query itself)
         = 9  (since each category has 10 files, minus 1 for the query)
    K    = 10 (number of retrieved results)
    P(k) = precision at cut-off k  =  (# relevant items in top-k) / k
    rel(k) = 1 if the file at rank k is in the same category, 0 otherwise
```

AP rewards systems that place relevant items at the **top** of the ranked list.
A perfect retrieval (all 9 category-mates in ranks 1–9) gives AP = 1.0;
a system that retrieves all 9 relevant items but only at ranks 2–10 will receive
a lower AP than one that retrieves them at ranks 1–9.

#### Mean Average Precision (MAP)

```
       1    N
MAP = ───  Σ  AP(q_i)
       N  i=1
```

MAP is computed over all N = 100 queries and summarised into a single number
representing the system's overall retrieval performance.

---

## 3. Experimental Setup

### 3.1 Hardware & Software

| Item               | Value                                    |
|--------------------|------------------------------------------|
| Language           | Python 3.10+                             |
| Audio library      | librosa 0.10+                            |
| ML library         | scikit-learn 1.4+                        |
| Data manipulation  | pandas 2.0+, numpy 1.24+                 |
| Interface          | Streamlit 1.32+                          |
| Sample rate        | 22 050 Hz (after resampling)             |
| FFT window (N_FFT) | 2 048 samples                            |
| Hop length         | 512 samples                              |
| MFCC coefficients  | 40                                       |
| Feature vector dim | 284                                      |
| Similarity metric  | Cosine similarity                        |
| Top-K              | 10                                       |

### 3.2 Dataset

- 100 audio files organised into 10 categories, 10 files per category.
- File formats supported: `.wav`, `.mp3`, `.flac`, `.ogg`.
- All files resampled to 22 050 Hz mono during feature extraction.

### 3.3 Evaluation Protocol

- **Leave-one-in** protocol: every file serves as a query in turn.
- Relevance ground truth: a file is relevant iff its category folder matches
  the query's category folder.
- Metric: MAP@10 (mean average precision with 10 retrieved results per query).
- Target: MAP ≥ 0.80 (80%).

### 3.4 Reproducibility

Feature extraction is deterministic (no random elements). The `features.pkl`
and `scaler.pkl` artefacts are saved to disk after the first run; subsequent
runs load them directly, guaranteeing identical results.

---

## 4. File Structure

```
audio_ir_system/
├── data_loading.py        # Dataset scanning and DataFrame construction
├── feature_extraction.py  # Per-file feature extraction + batch offline pass
├── retrieval.py           # Cosine-similarity-based ranking
├── evaluation.py          # AP / MAP calculation and report generation
├── app.py                 # Streamlit interface
├── requirements.txt       # Python dependencies
├── REPORT.md              # This document
│
├── features.pkl           # (generated) Normalised feature matrix (N × 284)
├── scaler.pkl             # (generated) Fitted StandardScaler
│
└── dataset/               # (user-supplied)
    ├── category1/
    │   ├── audio1.wav
    │   └── …
    └── category10/
        └── …
```

---

## 5. Quick-Start Guide

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your dataset at  ./dataset/<category>/<file>.wav

# 3. (Optional) Pre-extract features from the command line
python - <<'EOF'
from data_loading import load_dataset
from feature_extraction import offline_extract_all

df = load_dataset("dataset")
offline_extract_all(df, output_dir=".")
EOF

# 4. Launch the Streamlit app
streamlit run app.py
```

The first launch will extract features (≈ 1–2 minutes for 100 files).
All subsequent launches load the cached `features.pkl` instantly.

---

## 6. Design Decisions & Justifications

### Why not use raw waveform similarity?
Raw waveform comparison is sensitive to phase shifts and time offsets. Feature
extraction compresses each file into a compact statistical summary that is
invariant to short time shifts.

### Why [mean, std] summarisation?
A single mean across frames loses information about variance. Including the
standard deviation captures whether a feature is stable (low std) or highly
dynamic (high std), which is strongly category-discriminative.

### Why include MFCC deltas?
Static MFCCs capture what the sound *looks like* at any instant; deltas capture
*how it changes*. For categories that differ primarily in rhythm or articulation
(e.g. speech vs music), deltas provide critical discriminating power.

### Why z-score normalise?
Without normalisation, the spectral centroid (values in the thousands of Hz)
would dominate cosine similarity over ZCR (values near 0). Z-scoring puts all
features on an equal footing.

### Why cosine similarity (not Euclidean distance)?
After z-score normalisation, both metrics perform similarly, but cosine
similarity is more robust to residual scale differences and is the standard
choice in information retrieval literature.
