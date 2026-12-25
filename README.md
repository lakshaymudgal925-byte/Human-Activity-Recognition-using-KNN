# Human Activity Recognition using KNN Classification

An end-to-end machine-learning project that predicts six human activities from
smartphone accelerometer and gyroscope features using an optimized
K-Nearest Neighbors (KNN) classifier.

## 1. Problem statement

Classify a sensor window into one of six activities:

- WALKING
- WALKING_UPSTAIRS
- WALKING_DOWNSTAIRS
- SITTING
- STANDING
- LAYING

The UCI HAR dataset contains 10,299 observations and 561 engineered features.
It was collected from 30 volunteers carrying a waist-mounted smartphone.
The official training and test sets are split by participant.

**Important:** The model uses pre-engineered feature vectors. It does not
accept raw sensor streams from a phone without implementing the original
signal-processing and feature-extraction process.

## 2. Dataset

Official UCI repository:
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

The downloader retrieves the official ZIP archive and extracts it into
`data/raw/UCI HAR Dataset/`.

Dataset citation:

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013).
Human Activity Recognition Using Smartphones. UCI Machine Learning Repository.
https://doi.org/10.24432/C54S4K

License: CC BY 4.0. Attribute the original dataset authors when redistributing.

## 3. Folder structure

```text
har_knn_classification/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── raw/                 # downloaded dataset (not committed)
├── artifacts/
│   ├── models/              # trained model and metadata
│   ├── metrics/             # JSON, CSV reports and predictions
│   └── figures/             # evaluation charts
└── src/
    ├── __init__.py
    ├── config.py
    ├── data_loader.py
    └── train.py
```

## 4. Setup (Windows PowerShell)

Open PowerShell in the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 5. Download and inspect data

```powershell
python -m src.data_loader
```

The script downloads and extracts the dataset, then reports the train/test
shapes and training label distribution.

## 6. Train and optimize KNN

```powershell
python -m src.train
```

The training script:

1. Loads the official subject-independent train/test split.
2. Uses a `Pipeline` containing `StandardScaler` and `KNeighborsClassifier`.
3. Runs `RandomizedSearchCV` with stratified 3-fold cross-validation.
4. Optimizes macro-F1 across neighbor count, distance weighting and
   Manhattan/Euclidean distance (`p=1` or `p=2`).
5. Refits the best pipeline on all official training observations.
6. Evaluates exactly once on the untouched official test set.
7. Saves the model, metadata, metrics, predictions and charts.

The search can take several minutes depending on CPU and available memory.
KNN prediction is computationally more expensive than model fitting because
it compares new observations with stored training observations.

## 7. Evaluation outputs

After training, inspect:

- `artifacts/metrics/test_metrics.json`
- `artifacts/metrics/classification_report.csv`
- `artifacts/metrics/cv_results.csv`
- `artifacts/metrics/test_predictions.csv`
- `artifacts/figures/confusion_matrix.png`
- `artifacts/figures/class_metrics.png`
- `artifacts/figures/cv_top_candidates.png`

Report accuracy, balanced accuracy, macro precision, macro recall, macro-F1
and weighted-F1. For six-class classification, macro-F1 is useful because it
weights each activity class equally.

Do not hard-code expected accuracy. Results depend on software versions,
search candidates and random seed.

## 8. Run Streamlit dashboard

Train the model first, then:

```powershell
streamlit run app.py
```

Dashboard pages:

- **Overview:** test metrics, official split size and test label distribution.
- **Model evaluation:** confusion matrix, class metrics, CV candidates and report.
- **Try a prediction:** select a held-out test row and inspect class probabilities.
- **Upload feature data:** upload a CSV with the exact 561 UCI feature columns.

For deployment on Streamlit Community Cloud, push the source code and
`requirements.txt` to GitHub. Do not commit the dataset ZIP, virtual
environment or generated model artifacts. Because the app needs the model
and evaluation files, either run training during deployment (not recommended
for every app start) or store the generated artifacts in a suitable release
or external artifact store and include a download/setup step.

## 9. GitHub

```powershell
git init
git add .
git commit -m "Build optimized KNN human activity recognition project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/har-knn-classification.git
git push -u origin main
```

If the remote already exists, use `git remote set-url origin <URL>` instead
of adding it again.

## 10. Methodology notes and limitations

- The official participant split is retained to reduce participant leakage.
- Scaling is fitted inside the pipeline during each CV fold.
- Hyperparameter tuning uses only training data; the test set is held out.
- The original dataset is windowed and feature-engineered; this project does
  not perform live sensor acquisition.
- Similar static postures (notably sitting and standing) may be harder to
  distinguish.
- This is an educational/research model, not a medical or safety-critical
  activity monitor.
