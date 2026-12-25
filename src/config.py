
"""Project paths and shared configuration."""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EXTRACTED_DATA_DIR = RAW_DATA_DIR / "UCI HAR Dataset"

# Artifact directories
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

# Saved model and metadata
MODEL_PATH = MODEL_DIR / "KNN_class_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Evaluation output files
METRICS_PATH = METRICS_DIR / "test_metrics.json"
CLASS_REPORT_PATH = METRICS_DIR / "classification_report.csv"
CV_RESULTS_PATH = METRICS_DIR / "cv_results.csv"
PREDICTIONS_PATH = METRICS_DIR / "test_predictions.csv"

# Plot output files
CONFUSION_MATRIX_PATH = FIGURES_DIR / "confusion_matrix.png"
CLASS_METRICS_PATH = FIGURES_DIR / "class_metrics.png"
CV_SCORE_PATH = FIGURES_DIR / "cv_top_candidates.png"

# Model training settings
RANDOM_STATE = 42
N_ITER_SEARCH = 24
CV_FOLDS = 3

# Human activity labels
ACTIVITY_NAMES = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}


def create_directories():
    """Create all required project directories."""
    for path in (
        RAW_DATA_DIR,
        ARTIFACTS_DIR,
        MODEL_DIR,
        METRICS_DIR,
        FIGURES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
