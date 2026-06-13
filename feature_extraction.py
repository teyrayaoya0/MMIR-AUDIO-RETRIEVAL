"""
feature_extraction.py
---------------------
Extracts a rich, normalised feature vector from every audio file in the dataset
and persists the result to disk so the Streamlit app never re-computes features
at query time.

Feature set
-----------
The goal is a high MAP (≥ 80 %).  A single MFCC vector captures timbral texture
but misses pitch, rhythm, and energy.  We therefore stack six complementary
descriptor families:

1. MFCC (40 coefficients)        – captures spectral envelope / timbre
2. MFCC delta (40)               – first-order dynamics (how MFCC changes)
3. MFCC delta-delta (40)         – second-order dynamics (acceleration)
4. Chroma (12)                   – pitch-class content / harmony
5. Spectral contrast (7 bands)   – perceived loudness differences across sub-bands
6. Spectral centroid (1)         – "brightness" of the sound
7. Zero-crossing rate (1)        – proxy for noisiness / percussiveness
8. RMS energy (1)                – overall loudness

Each descriptor is summarised as [mean, std] across the time axis, giving a
final concatenated vector of length ≈ 284 scalar values.

After extraction the vectors are z-score normalised (zero mean, unit variance)
using sklearn's StandardScaler so that no single feature family dominates the
cosine similarity calculation.
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
import librosa
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew 
warnings.filterwarnings("ignore")   # suppress librosa UserWarnings

# add more statistical summaries beyond mean and std
def _stat(x: np.ndarray) -> np.ndarray:
    """
    Summarise a 2-D feature matrix (features × frames) as [mean, std, skew].
    Returns a 1-D array of length  3 × n_features.
    """
    return np.concatenate([
        np.mean(x, axis=1),
        np.std(x, axis=1),
        np.median(x, axis=1),
        np.min(x, axis=1),
        np.max(x, axis=1),
        skew(x, axis=1)
    ])

# ── tuneable constants ───────────────────────────────────────────────────────
TARGET_SR     = 22050   # resample everything to this sample rate
N_MFCC        = 80      # number of MFCC coefficients
HOP_LENGTH    = 512     # STFT hop length in samples
N_FFT         = 2048    # FFT window size
FEATURE_CACHE = "features.pkl"   # file written by offline_extract_all()
SCALER_CACHE  = "scaler.pkl"     # fitted StandardScaler  (needed at query time)
# ─────────────────────────────────────────────────────────────────────────────


# ── low-level helpers ─────────────────────────────────────────────────────────

def _load_audio(file_path: str, sr: int = TARGET_SR) -> tuple:
    """
    Load an audio file, convert to mono, and resample to TARGET_SR.

    Returns (y, sr) where y is a 1-D numpy array.
    Raises RuntimeError on any librosa failure.
    """
    try:
        y, sr_loaded = librosa.load(file_path, sr=sr, mono=True)
        # Basic sanity check – skip completely silent files
        if np.max(np.abs(y)) < 1e-9:
            raise ValueError("Audio file is silent.")
        return y, sr_loaded
    except Exception as exc:
        raise RuntimeError(f"Cannot load '{file_path}': {exc}") from exc


def _normalise_audio(y: np.ndarray) -> np.ndarray:
    """
    Peak-normalise waveform to [-1, 1].
    This makes RMS energy comparable across recordings with different gain.
    """
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y


def _stat(x: np.ndarray) -> np.ndarray:
    """
    Summarise a 2-D feature matrix (features × frames) as [mean, std].
    Returns a 1-D array of length  2 × n_features.
    """
    return np.concatenate([np.mean(x, axis=1), np.std(x, axis=1)])


# ── single-file feature extractor ────────────────────────────────────────────

def extract_features(file_path: str) -> np.ndarray:
    """
    Extract and concatenate all audio features for a single file.

    Steps
    -----
    1. Load + mono + resample
    2. Peak-normalise
    3. Compute each descriptor
    4. Summarise per descriptor as [mean, std]
    5. Concatenate into one flat vector

    Parameters
    ----------
    file_path : str  –  path to the audio file

    Returns
    -------
    np.ndarray  –  1-D float64 feature vector (not yet globally normalised)
    """
    y, sr = _load_audio(file_path)
    y     = _normalise_audio(y)

    # ── 1. MFCCs ──────────────────────────────────────────────────────────────
    mfcc        = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                        n_fft=N_FFT, hop_length=HOP_LENGTH)
    mfcc_delta  = librosa.feature.delta(mfcc, order=1)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # ── 2. Chroma (STFT-based) ────────────────────────────────────────────────
    stft   = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)

    # ── 3. Spectral contrast ──────────────────────────────────────────────────
    spec_contrast = librosa.feature.spectral_contrast(
        S=stft, sr=sr, n_bands=6)    # 7 bands (6 + 1 valence)

    # ── 4. Spectral centroid ──────────────────────────────────────────────────
    spec_centroid = librosa.feature.spectral_centroid(
        S=stft, sr=sr)               # shape (1, T)

    # ── 5. Zero-crossing rate ─────────────────────────────────────────────────
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)

    # ── 6. RMS energy ─────────────────────────────────────────────────────────
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)

    # mel spectogram statistics
    mel_spec = librosa.feature.melspectrogram(y=y,sr=sr, n_mels=128, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    #harmonic-percussive source separation (HPSS) features
    harmonic = librosa.effects.harmonic(y)
    tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr)

    # ── Summarise and concatenate ─────────────────────────────────────────────
    feature_vector = np.concatenate([
        _stat(mfcc),            # 80
        _stat(mfcc_delta),      # 80
        _stat(mfcc_delta2),     # 80
        _stat(chroma),          # 24
        _stat(spec_contrast),   # 14
        _stat(spec_centroid),   #  2
        _stat(zcr),             #  2
        _stat(rms),             #  2
        _stat(mel_spec_db),
        _stat(tonnetz)
    ])                          

    return feature_vector.astype(np.float64)


# ── offline batch extraction ──────────────────────────────────────────────────

def offline_extract_all(
    df: pd.DataFrame,
    output_dir: str = ".",
    force_recompute: bool = False,
) -> tuple:
    """
    Extract features for every file in the dataset, apply global z-score
    normalisation, and save the result.

    If 'features.pkl' and 'scaler.pkl' already exist in output_dir and
    force_recompute is False, the cached versions are loaded instead.

    Parameters
    ----------
    df            : pd.DataFrame   – from data_loading.load_dataset()
    output_dir    : str            – where to write .pkl files
    force_recompute : bool         – ignore existing cache when True

    Returns
    -------
    (feature_matrix, scaler, df)
        feature_matrix : np.ndarray  shape (N, D)  – normalised feature vectors
        scaler         : StandardScaler             – fitted scaler
        df             : pd.DataFrame               – original df (unchanged)
    """
    feat_path   = os.path.join(output_dir, FEATURE_CACHE)
    scaler_path = os.path.join(output_dir, SCALER_CACHE)

    # ── try loading cache ─────────────────────────────────────────────────────
    if not force_recompute and os.path.exists(feat_path) and os.path.exists(scaler_path):
        print("[feature_extraction] Loading cached features …")
        with open(feat_path,   "rb") as f: feature_matrix = pickle.load(f)
        with open(scaler_path, "rb") as f: scaler         = pickle.load(f)
        print(f"[feature_extraction] Loaded {feature_matrix.shape[0]} vectors "
              f"of dimension {feature_matrix.shape[1]}.")
        return feature_matrix, scaler, df

    # ── compute from scratch ─────────────────────────────────────────────────
    print(f"[feature_extraction] Extracting features for {len(df)} files …")
    raw_vectors = []
    failed      = []

    for idx, row in df.iterrows():
        try:
            vec = extract_features(row["file_path"])
            raw_vectors.append(vec)
            if (idx + 1) % 10 == 0:
                print(f"  {idx + 1}/{len(df)} done …")
        except RuntimeError as e:
            print(f"  [WARNING] Skipping file_id={row['file_id']}: {e}")
            # use a zero vector as placeholder so indices remain aligned
            raw_vectors.append(np.zeros_like(raw_vectors[0]))
            failed.append(row["file_id"])

    raw_matrix = np.vstack(raw_vectors)   # shape (N, 284)

    # ── replace any NaN/Inf that might have slipped through ─────────────────
    raw_matrix = np.nan_to_num(raw_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    # ── global z-score normalisation ─────────────────────────────────────────
    scaler         = StandardScaler()
    feature_matrix = scaler.fit_transform(raw_matrix)

    # ── persist ───────────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    with open(feat_path,   "wb") as f: pickle.dump(feature_matrix, f)
    with open(scaler_path, "wb") as f: pickle.dump(scaler,         f)

    print(f"\n[feature_extraction] Done. Feature matrix shape: {feature_matrix.shape}")
    if failed:
        print(f"  Files that failed (zero-vector used): file_ids {failed}")

    return feature_matrix, scaler, df


# ── query-time helper ─────────────────────────────────────────────────────────

def extract_query_features(file_path: str, scaler: StandardScaler) -> np.ndarray:
    """
    Extract and normalise features for a single query file at retrieval time.

    Uses the SAME scaler that was fitted during offline processing so the
    query vector lives in the same feature space as the database vectors.

    Parameters
    ----------
    file_path : str              – path to the query audio file
    scaler    : StandardScaler   – fitted scaler loaded from scaler.pkl

    Returns
    -------
    np.ndarray  –  1-D normalised feature vector, shape (284,)
    """
    raw = extract_features(file_path)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    return scaler.transform(raw.reshape(1, -1)).flatten()
