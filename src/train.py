"""
Train and compare five supervised classification algorithms on the Adult dataset.

Run from the repository root:
    python src/train.py
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

RANDOM_STATE = 42
TEST_SIZE = 0.20
OUTPUT_DIR = Path("outputs")


def load_dataset():
    """Download/load the Adult dataset from OpenML."""
    print("Loading Adult Census Income dataset from OpenML...")
    dataset = fetch_openml(name="adult", version=2, as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()

    # Normalize target labels so positive class is consistently '>50K'.
    y = y.astype(str).str.strip().str.replace(".", "", regex=False)
    y = y.map({"<=50K": 0, ">50K": 1})

    if y.isna().any():
        raise ValueError("Unexpected target labels found. Inspect the OpenML dataset version.")

    # OpenML may represent missing values as '?' in categorical columns.
    X = X.replace("?", pd.NA)
    return X, y.astype(int)


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=5, class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=18, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=9, weights="distance"
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
            probability=True, random_state=RANDOM_STATE
        ),
    }


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset()
    print(f"Dataset shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts(normalize=True).rename('proportion')}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(X)
    models = build_models()

    results = []
    reports = []
    fitted_models = {}

    for name, estimator in models.items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        }
        results.append(row)
        reports.append(
            f"\n{'=' * 72}\n{name}\n{'=' * 72}\n"
            + classification_report(
                y_test, predictions, target_names=["<=50K", ">50K"], zero_division=0
            )
        )
        fitted_models[name] = (pipeline, predictions)
        print(
            f"Accuracy={row['Accuracy']:.4f} | "
            f"Precision={row['Precision']:.4f} | "
            f"Recall={row['Recall']:.4f} | "
            f"F1={row['F1-score']:.4f} | ROC-AUC={row['ROC-AUC']:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    with (OUTPUT_DIR / "classification_report.txt").open("w", encoding="utf-8") as file:
        file.write("Classification reports — Adult Census Income\n")
        file.write("Positive class: income >50K\n")
        file.write("\n".join(reports))

    # Comparison chart ranked by F1-score.
    chart_df = results_df.sort_values("F1-score", ascending=True)
    plt.figure(figsize=(10, 6))
    bars = plt.barh(chart_df["Model"], chart_df["F1-score"])
    plt.xlabel("Test F1-score")
    plt.title("Supervised Learning Model Comparison (Adult Dataset)")
    plt.xlim(0, 1)
    plt.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, chart_df["F1-score"]):
        plt.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=200)
    plt.close()

    # Confusion matrix panel.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()
    for ax, (name, (_, predictions)) in zip(axes, fitted_models.items()):
        ConfusionMatrixDisplay(
            confusion_matrix(y_test, predictions),
            display_labels=["<=50K", ">50K"],
        ).plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(name)
    axes[-1].axis("off")
    fig.suptitle("Confusion Matrices — Same Test Set", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=200)
    plt.close(fig)

    best = results_df.iloc[0]
    worst = results_df.iloc[-1]
    print("\n=== FINAL RANKING (by F1-score) ===")
    print(results_df.to_string(index=False, formatters={
        col: (lambda value: f"{value:.4f}") for col in
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    }))
    print(f"\nBest by F1-score: {best['Model']} ({best['F1-score']:.4f})")
    print(f"Lowest by F1-score: {worst['Model']} ({worst['F1-score']:.4f})")
    print(f"\nSaved results and charts in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
