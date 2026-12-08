import os
from pyexpat import model
import sqlite3
from pathlib import Path

#The model currently only outputs 0 or 1, needs to be fixed#

## These libraries need to be installed if not done already ##
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, SGDClassifier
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
from sklearn.preprocessing import StandardScaler

#Using gradient descent, we will try to improve our logistic regression model.
#This file is intended to be used to observe and fine-tune the various gradient descent parameters. 
#Gradient descent will be performed through SGDClassifier provided by sk-learn

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "project_analysis_output"
CLEANED_CSV = OUTPUT_DIR / "county_day_dataset.csv"

##Modified version of the classification report in analyis.py to include features relevant to gradient descent 
def sgdc_classification_report(name, loss, regularization, alpha, model, x_test, y_test):
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    report = {
        "Name": name,
        "Loss Function": loss,
        "Regularization": regularization,
        "Alpha": alpha,        
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "R^2": r2_score(y_test, predictions),
    }
    matrix = confusion_matrix(y_test, predictions)

    print(f"\n Classification: {name}")
    print(f" Loss Function: {loss}, "
          f"Regularization: {regularization}, Alpha: {alpha}")
    for metric, value in report.items():
        if metric not in ["Name", "Loss Function", "Regularization"]:
            if isinstance(value, (int, float)):
                print(f"{metric}: {value:.6f}")
            else:
                print(f"{metric}: {value}")
    print("confusion_matrix:", matrix.tolist())

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Normal", "High-risk"],
    )
    display.plot(cmap="Blues")
    plt.title(f"a={alpha}, reg={regularization} - 2022 Test Data")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{name}_a={alpha}_{regularization}_reg_confusion_matrix.png")
    plt.close()
    return report, predictions

def main():
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} does not exist, please run analysis.py before gradient_descent.py"
        )

    ##read data directly from the csv file created in analysis.py to save time from data processing
    data = pd.read_csv(CLEANED_CSV)

    #keep the same training and testing split that was applied in the orignal logistic regression model 

    training = data[data["year"] <= 2021].copy()
    testing = data[data["year"] == 2022].copy()
    high_risk_threshold = training["peak_customers_out"].quantile(0.75)
    training["high_risk"] = (training["peak_customers_out"] >= high_risk_threshold).astype(int)
    testing["high_risk"] = (testing["peak_customers_out"] >= high_risk_threshold).astype(int)

    print(f"\nHigh-risk threshold (training 75th percentile): {high_risk_threshold:.2f} customers")
    print(
        f"Training: {len(training):,} records; "
        f"2022 testing: {len(testing):,} records"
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
            #StandardScaler applied to ensure gradient descent applies on the same scale, enabling convergence 
            ("numeric", StandardScaler(), available_numeric),
        ]
    )

    x_train = training[categorical_features + available_numeric]
    x_test = testing[categorical_features + available_numeric]
    y_train = training["high_risk"]
    y_test = testing["high_risk"]

    #hyperparameters for the SGDClassifier
    loss = 'log_loss'
    regularization = 'l2'
    alpha = 0.0001
    sgdc = Pipeline(
        [
            ("preprocess", preprocessor),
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

    sgdc.fit(x_train, y_train)
    sgdc_report, sgdc_predictions = sgdc_classification_report("SGD Classifier", loss, regularization, alpha, sgdc, x_test, y_test)

    #Known parameters from the test split
    test_output = testing[
            [
                "date",
                "fips_code",
                "county",
                "state",
                "peak_customers_out",
                "high_risk",
            ]
        ].copy()

    #append the predictions from the SGDC classifier to test ouputs
    test_output["sgdc_prediction"] = sgdc_predictions
    test_output.to_csv(OUTPUT_DIR / "2022_sgdc_test_predictions.csv", index=False)
    joblib.dump(sgdc, OUTPUT_DIR / "sgdc_model.joblib")

    #save classification info into a csv file 
    classification_metrics = pd.DataFrame([sgdc_report])
    classification_metrics.to_csv(
        OUTPUT_DIR / "sgdc_classification_metrics.csv"
    )

    print(f"\nSaved models and reports to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
