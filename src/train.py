"""Train , optimize and evaluatea selected KNN classifier."""
import joblib 
import json 
import matplotlib.pyplot as plt 
import pandas as pd 
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score,
    balanced_accuracy_score,
    precision_score,confusion_matrix,
    recall_score, classification_report,
)

from src.config import (
    RANDOM_STATE, N_ITER_SEARCH, CV_FOLDS,
    MODEL_PATH, METADATA_PATH, METRICS_PATH, CONFUSION_MATRIX_PATH, CLASS_METRICS_PATH,
    CLASS_REPORT_PATH, CV_RESULTS_PATH, PREDICTIONS_PATH,CV_SCORE_PATH,
    create_directories
)
from src.data_loader import download_dataset, load_split

def main():
    create_directories()
    download_dataset()
    
    print("Load the official subject-independent split....")
    X_train, y_train,_ = load_split('train')
    X_test, y_test,_  = load_split("test")
    
    print(f"Train: {X_train.shape}; Test: {X_test.shape}")
    print("Building Standarscaler + KKN pipline....")
    
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(algorithm = "auto", n_jobs = -1))
    ])
    
    param_distributions = {
        "knn__n_neighbors": [3, 5, 7, 9, 11, 13, 15, 19, 23, 27, 31],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ['minkowski'],
        "knn__p": [1, 2],
    }
    
    cv = StratifiedKFold(
        n_splits = CV_FOLDS, shuffle = True, random_state = RANDOM_STATE
    )
    
    search = RandomizedSearchCV(
        estimator = pipeline,
        param_distributions = param_distributions,
        n_iter = N_ITER_SEARCH,
        scoring = "f1_macro",
        cv = cv,
        n_jobs = -1,
        random_state = RANDOM_STATE,
        verbose = 2,
        refit = True,
        return_train_score= True,
        error_score = "raise"
    )
    
    print("\\nStarting randomized hyperparameters_score.")
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    
    print("\\nBest parameters:")
    print(search.best_params_)
    print(f"Best mean cv macro-F1: {search.best_score_:.4f}")
    y_pred = best_model.predict(X_test)
    
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_score(y_test, y_pred, average = "macro", zero_division = 0)),
        "macro_recall": float(recall_score(y_test, y_pred, average = "macro", zero_division = 0)),
        "macro_f1": float(f1_score(y_test, y_pred, average = "macro", zero_division = 0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average = "weighted", zero_division = 0)),
        "best_cv_macro_f1": float(search.best_score_),
        "best_params": search.best_params_,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1])
    }
    
    report = classification_report(
        y_test, y_pred, output_dict = True, zero_division = 0
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(CLASS_REPORT_PATH, index = True)
    
    pd.DataFrame(search.cv_results_).sort_values(
        "rank_test_score"
    ).to_csv(CV_RESULTS_PATH, index= False)
    
    pd.DataFrame({
        "actual": y_test.reset_index(drop = True),
        "predicted": pd.Series(y_pred)
    }).to_csv(PREDICTIONS_PATH, index = False)
    
    # Save evaluation metrics
    print("\nSaving evaluation metrics...")

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
       json.dump(metrics, file, indent=4)

# Save trained model
    print("\nSaving trained model...")
    print("Model path:", MODEL_PATH)

    joblib.dump(best_model, MODEL_PATH, compress=3)

    print("Model saved successfully!")
    print("File exists:", MODEL_PATH.exists())
    
    metadata = {
        "feature_names": X_train.columns.tolist(),
        "classes": best_model.classes_.tolist(),
        "best_params": search.best_params_,
        "model_type": "StandardScaler + KNeighborsClassifier"
    }
    with open(METADATA_PATH, "w", encoding = "utf-8") as file:
        json.dump(metadata, file, indent = 4)
        
    #confusion matrix graph
    labels = list(best_model.classes_)
    cm = confusion_matrix(y_test, y_pred, labels = labels)
    plt.figure(figsize = (10,8))
    sns.heatmap(
        cm, annot = True, fmt = "d", cmap = "Blues",
        xticklabels = labels, yticklabels = labels
        
    )
    
    plt.title("KNN - Test Confusion Matrix")
    plt.xlabel("Producted activity")
    plt.ylabel("Actual activity")
    plt.xticks(rotation = 35, ha = "right")
    plt.yticks(rotation = 0)
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi = 150)
    
    class_rows = report_df.loc[
    labels,
    ["precision", "recall", "f1-score"]
]
    
    ax = class_rows.plot(kind = "bar", figsize = (11, 6), ylim = (0, 1.05))
    ax.set_title("Per-class test performance")
    ax.set_ylabel("Score")
    ax.set_xlabel("Activity")
    ax.legend(loc = "lower right")
    plt.xticks(rotation = 30, ha = "right")
    plt.tight_layout()
    plt.savefig(CLASS_METRICS_PATH, dpi = 150)
    plt.close()
    
    #tOP cv candation graph
    cv_df = pd.DataFrame(search.cv_results_).sort_values(
            "mean_test_score", ascending=False
    ).head(10).copy()
    cv_df["candidate"] = [
            f"k={row['param_knn__n_neighbors']}, "
            f"{row['param_knn__weights']}, p={row['param_knn__p']}"
            for _, row in cv_df.iterrows()
    ]
    plt.figure(figsize=(11, 6))
    sns.barplot(data=cv_df, x="mean_test_score", y="candidate")
    plt.title("Top 10 hyperparameter candidates — CV macro-F1")
    plt.xlabel("Mean cross-validation macro-F1")
    plt.ylabel("Parameters")
    plt.tight_layout()
    plt.savefig(CV_SCORE_PATH, dpi=160)
    plt.close()
    
    print("\\nTEST METRICS")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        print("\\nClassification report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        print(f"\\nSaved model: {MODEL_PATH}")
        print(f"Saved metrics and plots under: {METRICS_PATH.parent}")
    
if __name__ == "__main__":
        main()
    