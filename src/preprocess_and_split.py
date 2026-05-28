from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    ALLOWED_AUDIO_EXTENSIONS,
    FEATURE_DIR,
    LANGUAGE_FOLDERS,
    MANIFEST_DIR,
    RANDOM_STATE,
    TEST_RATIO,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)


def iter_audio_files(folder: Path) -> Iterable[Path]:
    if not folder.exists():
        return []
    return sorted(
        file_path for file_path in folder.rglob("*") if file_path.suffix.lower() in ALLOWED_AUDIO_EXTENSIONS
    )


def build_manifest() -> pd.DataFrame:
    records = []
    for label, folder in LANGUAGE_FOLDERS.items():
        for file_path in iter_audio_files(folder):
            records.append(
                {
                    "filepath": str(file_path.resolve()),
                    "filename": file_path.name,
                    "label": label,
                    "extension": file_path.suffix.lower(),
                }
            )

    manifest = pd.DataFrame(records)
    if manifest.empty:
        raise FileNotFoundError(
            "Tidak ditemukan file audio pada folder data/raw. Pastikan dataset sudah ditempatkan dengan benar."
        )

    return manifest.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def split_manifest(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if abs((TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO) - 1.0) > 1e-9:
        raise ValueError("Proporsi split harus berjumlah 1.0")

    train_df, temp_df = train_test_split(
        manifest,
        test_size=1.0 - TRAIN_RATIO,
        random_state=RANDOM_STATE,
        stratify=manifest["label"],
    )

    validation_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_RATIO / (VALIDATION_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE,
        stratify=temp_df["label"],
    )

    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def ensure_output_dirs() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)


def save_splits(train_df: pd.DataFrame, validation_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    ensure_output_dirs()
    train_df.to_csv(MANIFEST_DIR / "train.csv", index=False)
    validation_df.to_csv(MANIFEST_DIR / "validation.csv", index=False)
    test_df.to_csv(MANIFEST_DIR / "test.csv", index=False)

    summary = pd.DataFrame(
        [
            {"split": "train", "count": len(train_df)},
            {"split": "validation", "count": len(validation_df)},
            {"split": "test", "count": len(test_df)},
        ]
    )
    summary.to_csv(MANIFEST_DIR / "split_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare audio manifests and split dataset")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Print the split summary without saving files",
    )
    args = parser.parse_args()

    manifest = build_manifest()
    train_df, validation_df, test_df = split_manifest(manifest)

    if args.preview:
        print(pd.DataFrame([
            {"split": "train", "count": len(train_df)},
            {"split": "validation", "count": len(validation_df)},
            {"split": "test", "count": len(test_df)},
        ]).to_string(index=False))
        return

    save_splits(train_df, validation_df, test_df)
    print("Split dataset berhasil disimpan ke data/processed/manifests")
    print(f"Train: {len(train_df)} | Validation: {len(validation_df)} | Test: {len(test_df)}")


if __name__ == "__main__":
    main()
