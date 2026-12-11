import pandas as pd
import seaborn as sns
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.impute import SimpleImputer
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


def main():
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} does not exist, please run analysis.py before pca.py"
        )

    ##read data directly from the csv file created in analysis.py to save time from data processing
    data = pd.read_csv(CLEANED_CSV)
    
    scaler = StandardScaler()

    train = data[data["year"] <= 2021].copy()
    test = data[data["year"] == 2022].copy()

    high_risk_threshold = train["peak_customers_out"].quantile(0.75)
    train["high_risk"] = (train["peak_customers_out"] >= high_risk_threshold).astype(int)
    test["high_risk"] = (test["peak_customers_out"] >= high_risk_threshold).astype(int)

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

    numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    lr_preprocessor = ColumnTransformer(
    transformers=[
        (
            "category",
            categorical_pipeline,
            categorical_features
        ),
        (
            "county_frequency",
            FrequencyEncoder(),
            ["county"]
        ),
        (
            "numeric",
            numeric_pipeline,
            available_numeric
        )
    ]
    )

        



    
    '''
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
    '''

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
    '''

    C_values = [0.001, 0.01, 0.1, 1, 10, 100]
    for c in C_values:
        logistic = Pipeline([
            ("preprocess", lr_preprocessor),
            ("model", LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                C=c,
                random_state=42
            ))
        ])
        logistic.fit(x_train, y_train)

        probabilities = logistic.predict_proba(x_train)[:, 1]

        auc = roc_auc_score(y_train, probabilities)
        print(f"C={c}: ROC-AUC={auc:.4f}")

    '''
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
    sgdc_report, sgdc_predictions = gradient_descent.sgdc_classification_report(f"SGD Classifier with PCA {num_components} PCs",
     loss, regularization, alpha, sgdc_PCA, x_test_pca, y_test) 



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
    test_output["sgdc_prediction"] = sgdc_predictions
    test_output["forest_prediction"] = forest_predictions
    test_output.to_csv(OUTPUT_DIR / "2022_test_predictions.csv", index=False)

    classification_metrics = pd.DataFrame([sgdc_report, forest_report])
    classification_metrics.to_csv(
        OUTPUT_DIR / "classification_metrics_with_PCA.csv",
        index=False,
    )
    
    




if __name__ == "__main__":
    main()



