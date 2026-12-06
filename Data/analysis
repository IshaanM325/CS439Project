import os
import sqlite3
from pathlib import Path

## These libraries need to be installed if not done already ##
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
##

BASE_DIR = Path(__file__).resolve().parent
OUTAGE_DB = BASE_DIR / "outagesE1.db"
COVERAGE_DB = BASE_DIR / "coverageE1.db"
OUTPUT_DIR = BASE_DIR / "project_analysis_output"


def load_county_day_data():
    if not OUTAGE_DB.exists():
        raise FileNotFoundError(
            f"{OUTAGE_DB} does not exist. Run eaglei.py before project_analysis.py."
        )

    query = """
        SELECT
            substr(run_start_time, 1, 10) AS date,
            fips_code,
            county,
            state,
            CAST(SUM(customers_out) AS INTEGER) AS total_customers_out,
            CAST(MAX(customers_out) AS INTEGER) AS peak_customers_out,
            COUNT(*) AS observation_count,
            AVG(CAST(substr(run_start_time, 12, 2) AS INTEGER)) AS average_observation_hour
        FROM outages
        GROUP BY substr(run_start_time, 1, 10), fips_code, county, state
    """

    with sqlite3.connect(OUTAGE_DB) as connection:
        data = pd.read_sql_query(query, connection)

    data["date"] = pd.to_datetime(data["date"])
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["day_of_year"] = data["date"].dt.day_of_year
    data["day_of_week"] = data["date"].dt.day_of_week
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    conditions = [
        data["month"].isin([12, 1, 2]),
        data["month"].isin([3, 4, 5]),
        data["month"].isin([6, 7, 8]),
    ]
    data["season"] = pd.Series(
        pd.NA,
        index=data.index,
        dtype="object",
    )
    data.loc[conditions[0], "season"] = "Winter"
    data.loc[conditions[1], "season"] = "Spring"
    data.loc[conditions[2], "season"] = "Summer"
    data.loc[data["month"].isin([9, 10, 11]), "season"] = "Fall"

    return data


def add_coverage_features(data):
    if not COVERAGE_DB.exists():
        print("coverageE1.db was not found. Coverage features will be omitted.")
        data["total_customers"] = pd.NA
        data["max_pct_covered"] = pd.NA
        return data

    state_codes = {"Connecticut": "CT", "New Jersey": "NJ", "New York": "NY"}
    with sqlite3.connect(COVERAGE_DB) as connection:
        coverage = pd.read_sql_query(
            "SELECT year, state, total_customers, max_covered, max_pct_covered "
            "FROM coverage",
            connection,
        )

    coverage["coverage_year"] = coverage["year"].astype(str).str.extract(r"/(\d{2})$")[0]
    coverage["coverage_year"] = pd.to_numeric(coverage["coverage_year"], errors="coerce") + 2000
    coverage = coverage.rename(columns={"state": "state_code"})
    data["state_code"] = data["state"].map(state_codes)

    data = data.merge(
        coverage,
        left_on=["state_code", "year"],
        right_on=["state_code", "coverage_year"],
        how="left",
    )
    data = data.drop(
        columns=["year_y", "state_code", "coverage_year"],
        errors="ignore",
    )
    data = data.rename(columns={"year_x": "year"})
    return data


def classification_report(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    report = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    matrix = confusion_matrix(y_test, predictions)
    print(f"\n{name} classification")
    for metric, value in report.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")
    print("confusion_matrix:", matrix.tolist())

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Normal", "High-risk"],
    )
    display.plot(cmap="Blues")
    plt.title(f"{name} - 2022 Test Data")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.close()
    return report, predictions


def plot_roc_curves(logistic, forest, x_test, y_test):
    plt.figure(figsize=(8, 6))

    for name, model in [
        ("Logistic Regression", logistic),
        ("Random Forest", forest),
    ]:
        probabilities = model.predict_proba(x_test)[:, 1]
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
        area = roc_auc_score(y_test, probabilities)
        plt.plot(
            false_positive_rate,
            true_positive_rate,
            linewidth=2,
            label=f"{name} (AUC = {area:.3f})",
        )

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("High-Risk Outage Classification - 2022 Test Data")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=200)
    plt.close()


def plot_feature_importance(forest, available_numeric):
    feature_names = forest.named_steps["preprocess"].get_feature_names_out()
    importances = forest.named_steps["model"].feature_importances_
    importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importances,
            }
        )
        .sort_values("importance", ascending=False)
        .head(15)
    )
    importance["feature"] = (
        importance["feature"]
        .str.replace("^category__", "", regex=True)
        .str.replace("^numeric__", "", regex=True)
        .str.replace("_", " ")
    )

    importance.plot(
        kind="barh",
        x="feature",
        y="importance",
        figsize=(10, 7),
        legend=False,
    )
    plt.gca().invert_yaxis()
    plt.xlabel("Random Forest Feature Importance")
    plt.ylabel("Feature")
    plt.title("Top Predictors of High-Risk County-Days")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=200)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_county_day_data()
    data = add_coverage_features(data)
    data.to_csv(OUTPUT_DIR / "county_day_dataset.csv", index=False)

    print(f"County-day records: {len(data):,}")
    print(f"Counties: {data['fips_code'].nunique()}")
    print(f"States: {', '.join(sorted(data['state'].unique()))}")
    print(f"Date range: {data['date'].min().date()} to {data['date'].max().date()}")

    train = data[data["year"] <= 2021].copy()
    test = data[data["year"] == 2022].copy()

    high_risk_threshold = train["peak_customers_out"].quantile(0.75)
    train["high_risk"] = (train["peak_customers_out"] >= high_risk_threshold).astype(int)
    test["high_risk"] = (test["peak_customers_out"] >= high_risk_threshold).astype(int)

    print(f"\nHigh-risk threshold (training 75th percentile): {high_risk_threshold:.2f} customers")
    print(
        f"Training: {len(train):,} records; "
        f"2022 test: {len(test):,} records"
    )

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
    available_numeric = [column for column in numeric_features if column in data.columns]

    preprocessor = ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", "passthrough", available_numeric),
        ]
    )

    x_train = train[categorical_features + available_numeric]
    x_test = test[categorical_features + available_numeric]
    y_train = train["high_risk"]
    y_test = test["high_risk"]

    logistic = Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    logistic.fit(x_train, y_train)
    logistic_report, logistic_predictions = classification_report(
        "Logistic Regression",
        logistic,
        x_test,
        y_test,
    )

    forest = Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=16,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    forest.fit(x_train, y_train)
    forest_report, forest_predictions = classification_report(
        "Random Forest",
        forest,
        x_test,
        y_test,
    )
    plot_roc_curves(logistic, forest, x_test, y_test)
    plot_feature_importance(forest, available_numeric)

    y_reg_train = train["peak_customers_out"].clip(lower=0)
    y_reg_test = test["peak_customers_out"].clip(lower=0)
    regression = Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=80,
                    max_depth=16,
                    min_samples_leaf=10,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    regression.fit(x_train, np.log1p(y_reg_train))
    regression_predictions = np.expm1(regression.predict(x_test))

    regression_report = {
        "model": "Random Forest Regressor",
        "mae": mean_absolute_error(y_reg_test, regression_predictions),
        "rmse": mean_squared_error(y_reg_test, regression_predictions) ** 0.5,
        "r2": r2_score(y_reg_test, regression_predictions),
    }
    print("\nRandom Forest Regressor")
    print(f"mae: {regression_report['mae']:.4f}")
    print(f"rmse: {regression_report['rmse']:.4f}")
    print(f"r2: {regression_report['r2']:.4f}")

    test_output = test[
        [
            "date",
            "fips_code",
            "county",
            "state",
            "peak_customers_out",
            "high_risk",
        ]
    ].copy()
    test_output["logistic_prediction"] = logistic_predictions
    test_output["forest_prediction"] = forest_predictions
    test_output["forest_regression_prediction"] = regression_predictions
    test_output.to_csv(OUTPUT_DIR / "2022_test_predictions.csv", index=False)

    classification_metrics = pd.DataFrame([logistic_report, forest_report])
    classification_metrics.to_csv(
        OUTPUT_DIR / "classification_metrics.csv",
        index=False,
    )
    pd.DataFrame([regression_report]).to_csv(
        OUTPUT_DIR / "regression_metrics.csv",
        index=False,
    )

    joblib.dump(logistic, OUTPUT_DIR / "logistic_model.joblib")
    joblib.dump(forest, OUTPUT_DIR / "random_forest_model.joblib")
    joblib.dump(regression, OUTPUT_DIR / "random_forest_regressor.joblib")

    top_counties = (
        test.groupby(["county", "state"], as_index=False)["peak_customers_out"]
        .mean()
        .sort_values("peak_customers_out", ascending=False)
        .head(15)
    )
    top_counties.plot(
        kind="barh",
        x="county",
        y="peak_customers_out",
        legend=False,
        figsize=(10, 7),
    )
    plt.gca().invert_yaxis()
    plt.xlabel("Average peak customers out")
    plt.title("Highest-Risk Counties in the 2022 Test Year")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_2022_risk_counties.png")
    plt.close()

    monthly = (
        data.groupby(["year", "month"], as_index=False)["peak_customers_out"]
        .mean()
    )
    monthly["period"] = pd.to_datetime(
        monthly["year"].astype(str)
        + "-"
        + monthly["month"].astype(str)
        + "-01"
    )
    plt.figure(figsize=(11, 6))
    plt.plot(
        monthly["period"],
        monthly["peak_customers_out"],
        marker=".",
    )
    plt.ylabel("Average peak customers out")
    plt.xlabel("Month")
    plt.title("Tri-State Outage Severity by Month")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_outage_trend.png")
    plt.close()

    print(f"\nSaved models and reports to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
