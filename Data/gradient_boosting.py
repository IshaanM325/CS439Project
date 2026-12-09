from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder




BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "project_analysis_output"
CLEANED_CSV = OUTPUT_DIR / "county_day_dataset.csv"

TRAIN_THROUGH_YEAR = 2020
VALIDATION_YEAR = 2021
TEST_YEAR = 2022
HIGH_RISK_QUANTILE = 0.75


def classification_metrics(y_true, probabilities, threshold, model_name):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "average_precision": average_precision_score(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
    }, predictions


def select_fbeta_threshold(y_true, probabilities, beta):
    """Choose a threshold that emphasizes recall (beta > 1)."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        raise ValueError("Cannot select a decision threshold from validation data.")

    beta_squared = beta ** 2
    fbeta_scores = (
        (1 + beta_squared) * precision[:-1] * recall[:-1]
        / (beta_squared * precision[:-1] + recall[:-1] + np.finfo(float).eps)
    )
    return float(thresholds[int(np.argmax(fbeta_scores))])

def select_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        raise ValueError("Cannot select a decision threshold from validation data.")

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + np.finfo(float).eps)
    )
    return float(thresholds[int(np.argmax(f1_scores))])



def main():
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} does not exist. Run project_analysis.py first."
        )

    data = pd.read_csv(CLEANED_CSV)
    required_columns = {
        "year",
        "peak_customers_out",
        "season",
        "state",
        "county",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    training = data[data["year"] <= TRAIN_THROUGH_YEAR].copy()
    validation = data[data["year"] == VALIDATION_YEAR].copy()
    testing = data[data["year"] == TEST_YEAR].copy()
    if training.empty or validation.empty or testing.empty:
        raise ValueError(
            "Expected non-empty training (<=2020), validation (2021), "
            "and test (2022) data splits."
        )

    high_risk_threshold = training["peak_customers_out"].quantile(
        HIGH_RISK_QUANTILE
    )
    for split in (training, validation, testing):
        split["high_risk"] = (
            split["peak_customers_out"] >= high_risk_threshold
        ).astype(int)

    numeric_features = [
        "month",
        "day_of_year",
        "day_of_week",
        "is_weekend",
        "observation_count",
        "average_observation_hour",
        "total_customers",
        "max_pct_covered",
    ]
    categorical_features = ["season", "state", "county"]
    available_numeric = [
        column for column in numeric_features if column in data.columns
    ]
    feature_columns = categorical_features + available_numeric

    preprocessor = ColumnTransformer(
        [
            (
                "category",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical_features,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                    ]
                ),
                available_numeric,
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=3,
                    min_samples_split=20,
                    min_samples_leaf=10,
                    subsample=0.8,
                    max_features=None,
                    random_state=42,
                ),
            ),
        ]
    )

    x_train = training[feature_columns]
    x_validation = validation[feature_columns]
    x_test = testing[feature_columns]
    y_train = training["high_risk"]
    y_validation = validation["high_risk"]
    y_test = testing["high_risk"]
    if y_train.nunique() != 2 or y_validation.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Each time split must contain both normal and high-risk labels.")

    model.fit(x_train, y_train)
    validation_probabilities = model.predict_proba(x_validation)[:, 1]

    beta = 1.5  # F2 threshold selection favors recall over precision.
    # F2 threshold selection favors recall over precision.
    selected_threshold = select_fbeta_threshold(
        y_validation, validation_probabilities, beta=beta
    )
    '''
    selected_threshold = select_f1_threshold(
        y_validation, validation_probabilities
    )
    '''
    test_probabilities = model.predict_proba(x_test)[:, 1]

    default_metrics, _ = classification_metrics(
        y_test,
        test_probabilities,
        0.5,
        "Gradient boosting (default threshold)",
    )
    tuned_metrics, test_predictions = classification_metrics(
        y_test,
        test_probabilities,
        selected_threshold,
        "Gradient boosting (validation F2-tuned threshold)",
    )
    metrics = pd.DataFrame([default_metrics, tuned_metrics])
    metrics.to_csv(OUTPUT_DIR / "gb_classification_metrics.csv", index=False)

    confusion = confusion_matrix(y_test, test_predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion,
        display_labels=["Normal", "High-risk"],
    )
    display.plot(cmap="Blues")
    plt.title(
        f"Gradient Boosting - 2022 Test Data "
        f"(validation threshold={selected_threshold:.3f})"
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"gb_confusion_matrix_f2_beta={beta}.png", dpi=200)
    plt.close()

    test_precision, test_recall, _ = precision_recall_curve(
        y_test, test_probabilities
    )
    tuned_precision = tuned_metrics["precision"]
    tuned_recall = tuned_metrics["recall"]
    plt.figure(figsize=(8, 6))
    plt.plot(test_recall, test_precision, label="Gradient boosting")
    plt.scatter(
        [tuned_recall],
        [tuned_precision],
        color="red",
        zorder=3,
        label=f"Validation-selected threshold={selected_threshold:.3f}",
    )
    plt.axhline(
        y_test.mean(),
        linestyle="--",
        color="gray",
        label=f"Positive prevalence={y_test.mean():.3f}",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - 2022 Test Data")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gb_precision_recall_curve.png", dpi=200)
    plt.close()

    
    test_output = testing[
        [
            column
            for column in [
                "date",
                "fips_code",
                "county",
                "state",
                "peak_customers_out",
                "high_risk",
            ]
            if column in testing.columns
        ]
    ].copy()
    test_output["risk_probability"] = test_probabilities
    test_output["gb_prediction"] = test_predictions
    test_output.to_csv(
        OUTPUT_DIR / "2022_gb_test_predictions.csv", index=False
    )
    
    joblib.dump(model, OUTPUT_DIR / "gb_model.joblib")

    print(f"High-risk cutoff (training {TRAIN_THROUGH_YEAR} 75th percentile): "
          f"{high_risk_threshold:.2f} customers")
    print(
        f"Rows: train={len(training):,}, validation={len(validation):,}, "
        f"test={len(testing):,}"
    )
    print(f"F1-optimized threshold selected on {VALIDATION_YEAR} validation data: "
          f"{selected_threshold:.6f}")
    print("\n2022 holdout metrics:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nConfusion matrix [normal, high-risk]: {confusion.tolist()}")
    print(f"Saved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
