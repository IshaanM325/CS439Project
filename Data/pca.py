import pandas as pd
import seaborn as sns
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression, SGDClassifier
import numpy as np
import gradient_descent
import analysis 


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "project_analysis_output"
CLEANED_CSV = OUTPUT_DIR / "county_day_dataset.csv"

def preprocess_data(data):
    key_features = [
        "month",
        "day_of_year",
        "day_of_week",
        "is_weekend",
        "observation_count",
        "average_observation_hour",
        "total_customers",
        "max_pct_covered",
        "season", 
        "state", 
        "county"
    ]

    categorical_features = ["season", "state"]

    key_data = data[key_features].copy()

    county_frequency = key_data["county"].value_counts(normalize=True)
    key_data["county"] = key_data["county"].map(county_frequency)

    converted_data = pd.get_dummies(key_data, columns=categorical_features, dtype=float)
    converted_data = pd.get_dummies(converted_data)

    return converted_data

def visualize_correlation(data):
    
    converted_data = preprocess_data(data)
    
    #correlation analysis
    outage_corr = converted_data.corr(method="pearson")
    sns.heatmap(outage_corr, vmin=-1, vmax=1, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Key Features")
    plt.tight_layout()
    plt.show()
    plt.close()

def visualize_PCA(data):
    converted_data = preprocess_data(data)
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(converted_data)
    pca_outages = PCA(n_components=16)
    X_pca = pca_outages.fit_transform(scaled_data)
    exp_var_ratio = pca_outages.explained_variance_ratio_
    cum_var = exp_var_ratio.cumsum()
    plt.figure(figsize=(10,6))
    threshold = np.ones_like(cum_var) * 0.9
    plt.plot(range(1, len(cum_var)+1), cum_var, marker='o', linestyle='-')
    plt.plot(range(1, len(cum_var)+1), threshold, color = "red", linestyle = "--")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Explained Variance vs Number of Components")
    plt.grid()
    plt.savefig(OUTPUT_DIR / "pca_explained_variance.png", dpi=200)
    plt.show()
    plt.close()
    print(exp_var_ratio)

def main():
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} does not exist, please run analysis.py before pca.py"
        )

    ##read data directly from the csv file created in analysis.py to save time from data processing
    data = pd.read_csv(CLEANED_CSV)
    #visualize_correlation(data)
    visual_pca_data = data.copy()
    #visualize_PCA(visual_pca_data)

    scaler = StandardScaler()

    train = data[data["year"] <= 2021].copy()
    test = data[data["year"] == 2022].copy()

    high_risk_threshold = train["peak_customers_out"].quantile(0.75)
    train["high_risk"] = (train["peak_customers_out"] >= high_risk_threshold).astype(int)
    test["high_risk"] = (test["peak_customers_out"] >= high_risk_threshold).astype(int)

    class FrequencyEncoder(BaseEstimator, TransformerMixin):
        def fit(self, x, y=None):
            x = pd.DataFrame(x)

            keys = x.astype(str).agg("|".join, axis=1)

            self.frequency_map = keys.value_counts(normalize=True).to_dict()
            return self
        def transform(self, x):
            x = pd.DataFrame(x)
            keys = x.astype(str).agg("|".join, axis=1)
            return keys.map(self.frequency_map).fillna(0).values.reshape(-1, 1)
        


    numeric_features = ["month",
                        "day_of_year",
                        "day_of_week",
                        "is_weekend",
                        "observation_count",
                        "average_observation_hour",
                        "total_customers",
                        "max_pct_covered"]
    categorical_features = ["season", "state"]
    available_numeric = [column for column in numeric_features if column in data.columns]
    frequency_features = ["county", "state"]

    lr_preprocessor = ColumnTransformer(
        transformers=[
            (
                "category",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features
        ),
            (
                "county_frequency",
                FrequencyEncoder(),
                ["county"]
            ),
            (
                "numeric",
                "passthrough",
                available_numeric
            )
        ]
    )

    x_train = train[categorical_features + ["county"] + available_numeric]
    x_test = test[categorical_features + ["county"] + available_numeric]
    y_train = train["high_risk"]
    y_test = test["high_risk"]

    num_components = 10

    pca_pipeline = Pipeline([
        ("preprocess", lr_preprocessor),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=num_components))
    ])

    x_train_pca = pca_pipeline.fit_transform(x_train)
    x_test_pca = pca_pipeline.transform(x_test)

    logistic_PCA = Pipeline(
        [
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

    loss = 'log_loss'
    regularization = 'l2'
    alpha = 0.0001
    sgdc_PCA = Pipeline(
        [
            (
                "model",
                SGDClassifier(
                    loss=loss,
                    penalty=regularization,
                    alpha=alpha,
                    max_iter=5000,
                    tol=0.0001,
                    eta0=0.01,
                    learning_rate="optimal",
                    class_weight=None,
                    average=True,
                    random_state=42
                )
            )
        ]
    )

    forest = Pipeline(
        [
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
    forest.fit(x_train_pca, y_train)
    forest_report, forest_predictions = analysis.classification_report(
        "Random Forest with PCA",
        forest,
        x_test_pca,
        y_test,
    )

    sgdc_PCA.fit(x_train_pca, y_train)
    sgdc_report, sgdc_predictions = gradient_descent.sgdc_classification_report(f"SGD Classifier with PCA {num_components} PCs", loss, regularization, alpha, sgdc_PCA, x_test_pca, y_test)

    logistic_PCA.fit(x_train_pca, y_train)
    logistic_PCA_report, logistic_PCA_predictions = analysis.classification_report(
        f"Logistic Regression with PCA ({num_components} PCs)",
        logistic_PCA,
        x_test_pca,
        y_test,
    )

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
    test_output["logistic_prediction"] = logistic_PCA_predictions
    test_output["sgdc_prediction"] = sgdc_predictions
    test_output["forest_prediction"] = forest_predictions
    test_output.to_csv(OUTPUT_DIR / "2022_test_predictions.csv", index=False)

    classification_metrics = pd.DataFrame([logistic_PCA_report, sgdc_report, forest_report])
    classification_metrics.to_csv(
        OUTPUT_DIR / "classification_metrics_with_PCA.csv",
        index=False,
    )
    probabilities = logistic_PCA.predict_proba(x_test_pca)[:, 1]

    print("Minimum:", probabilities.min())
    print("Maximum:", probabilities.max())
    print("Mean:", probabilities.mean())
    print("Median:", np.median(probabilities))
    print("Std:", probabilities.std())

    results = pd.DataFrame({
    "actual": y_test,
    "probability": probabilities
    })

    print(results.groupby("actual")["probability"].describe())

    
    




if __name__ == "__main__":
    main()



