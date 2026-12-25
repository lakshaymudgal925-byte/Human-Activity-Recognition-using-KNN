"""Download and load the official UCI HAR train/test files."""

from pathlib import Path 
import zipfile 
import requests
import pandas as pd 

from src.config import (
    RAW_DATA_DIR, EXTRACTED_DATA_DIR, ACTIVITY_NAMES,
    create_directories
)

# Official UCI repository archive. The archive contains the pre-defined
# subject-independent train/test split and the 561 feature names.

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)


def download_dataset():
    """Extract and verify the UCI HAR dataset."""

    create_directories()

    # Use the ZIP file that contains the actual dataset.
    zip_path = RAW_DATA_DIR / "UCI HAR Dataset.zip"

    required_file = EXTRACTED_DATA_DIR / "features.txt"

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Dataset ZIP file not found: {zip_path}"
        )

    # Extract only when the required dataset file is missing.
    if not required_file.exists():
        print("Extracting UCI HAR dataset...")

        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(RAW_DATA_DIR)

    # Verify extraction.
    if not required_file.exists():
        raise FileNotFoundError(
            f"Could not find features.txt at {required_file}"
        )

    print(f"Dataset ready: {EXTRACTED_DATA_DIR}")

def load_split(split = "train"):
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    
    base = EXTRACTED_DATA_DIR
    x_path = base / split/ f"X_{split}.txt"
    y_path = base / split / f"y_{split}.txt"
    subject_path = base / split/ f"subject_{split}.txt"
    
    if not x_path.exists():
        raise ValueError(
            f"Missing {x_path}. Run 'python -m src.data_loader' first."
        )
        
    feature_names = pd.read_csv(
        base  /"features.txt",
        sep = r"\s+",
        header = None,
        names = ["index", "feature"]
    )['feature'].tolist()
    
    # Make any repeated source feature names unique and deterministic.
    seen = {}
    unique_feature_names = []
    for name in feature_names:
        count = seen.get(name, 0)
        unique_feature_names.append(name if count == 0 else f"{name}__{count}")
        seen[name] = count + 1
        
    X = pd.read_csv(
        x_path, sep = r"\s+", header = None,  names = unique_feature_names,
    )
    
    y = pd.read_csv(y_path, sep = r"\s+", header = None, names = ["activity"])['activity']
    subjects = (
        pd.read_csv(subject_path, sep = r"\s+", header = None, names = ["subject"])["subject"]
        if subject_path.exists() else None
    )
    
    y = y.map(ACTIVITY_NAMES)
    if y.isna().any():
        raise ValueError("Unexpected activity IDs founds in y file.")
    return X, y, subjects

def main():
    download_dataset()
    X_train, y_train, _= load_split("train")
    X_test, y_test, _ = load_split("test")
    print(f"Training shape: {X_train.shape}; label: {y_train.shape}")
    print(f"Test shape: {X_test.shape}; labels: {y_test.shape}")
    
if __name__ == '__main__':
    main()