"""
data_loading.py
---------------
Responsible for scanning the dataset directory, collecting all audio file paths,
and organizing them with their associated category labels.

The category label is derived from the folder name purely for evaluation purposes
(relevance judgment). It is NEVER passed into the retrieval pipeline.
"""

import os
import pandas as pd
from pathlib import Path


def load_dataset(dataset_path: str) -> pd.DataFrame:
    """
    Recursively walk the dataset directory and collect all .wav (and .mp3) files.

    Each row in the returned DataFrame contains:
        - file_path  : absolute path to the audio file
        - filename   : base filename (e.g. "audio1.wav")
        - category   : name of the parent folder  ← used ONLY in evaluation
        - file_id    : unique integer index across the whole dataset

    Parameters
    ----------
    dataset_path : str
        Root folder that contains one sub-folder per category.

    Returns
    -------
    pd.DataFrame
        Sorted by (category, filename) for reproducibility.
    """
    supported_extensions = {".wav", ".mp3", ".flac", ".ogg"}
    records = []

    dataset_root = Path(dataset_path).resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_root}")

    # Walk only one level deep: dataset/category/audio_file
    for category_dir in sorted(dataset_root.iterdir()):
        if not category_dir.is_dir():
            continue
        category_name = category_dir.name

        for audio_file in sorted(category_dir.iterdir()):
            if audio_file.suffix.lower() in supported_extensions:
                records.append({
                    "file_path": str(audio_file),
                    "filename":  audio_file.name,
                    "category":  category_name,
                })

    if not records:
        raise ValueError(
            f"No audio files found under '{dataset_root}'. "
            "Check the path and that files end in .wav / .mp3 / .flac / .ogg"
        )

    df = pd.DataFrame(records).reset_index(drop=True)
    df.index.name = "file_id"
    df = df.reset_index()          # file_id becomes a regular column

    print(f"[data_loading] Found {len(df)} audio files "
          f"across {df['category'].nunique()} categories.")
    return df


def get_category_map(df: pd.DataFrame) -> dict:
    """
    Build a mapping  file_id -> category  for evaluation convenience.

    Parameters
    ----------
    df : pd.DataFrame
        Output of load_dataset().

    Returns
    -------
    dict  {file_id (int): category (str)}
    """
    return dict(zip(df["file_id"], df["category"]))


def summarise_dataset(df: pd.DataFrame) -> None:
    """Print a quick summary table to stdout."""
    summary = (
        df.groupby("category")
          .size()
          .reset_index(name="count")
    )
    print("\n=== Dataset Summary ===")
    print(summary.to_string(index=False))
    print(f"\nTotal files: {len(df)}\n")
