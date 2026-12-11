from pathlib import Path

##These libraries need to be installed, otherwise the code will produce an error##
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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

#This file contains the final power outage prediction models, using gradient boosting tuned with a threshold based
#on our validation data.

#Make sure that county_day_dataset.csv is in the Datasets folder, otherwise you will recieve an error.



#Output directories saved as constants
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output_files"
CLEANED_CSV = BASE_DIR / "Datasets" / "county_day_dataset.csv"

#Constants representing the train-validation-test split, and our definition of high risk
TRAIN_THROUGH_YEAR = 2020
VALIDATION_YEAR = 2021
TEST_YEAR = 2022
HIGH_RISK_QUANTILE = 0.75

#prints a report of the various metrics for each classification model 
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

#Selects a threshold that uses a f2 score to prioritize recall, using beta as a factor to determine the weight 
def select_fbeta_threshold(y_true, probabilities, beta):
    #Choose a threshold that emphasizes recall by modifying beta
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        raise ValueError("Cannot select a decision threshold from validation data.")

    beta_squared = beta ** 2
    fbeta_scores = (
        (1 + beta_squared) * precision[:-1] * recall[:-1]
        / (beta_squared * precision[:-1] + recall[:-1] + np.finfo(float).eps)
    )
    return float(thresholds[int(np.argmax(fbeta_scores))])

#Selects a threshold that uses a f1 score to balance recall and precision 
def select_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        raise ValueError("Cannot select a decision threshold from validation data.")

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + np.finfo(float).eps)
    )
    return float(thresholds[int(np.argmax(f1_scores))])

#Plots the most important features for classification found by the random forest classifier 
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
    #Make sure the county_day_dataset is in the Datasets folder before execution 
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} does not exist. Make sure county_day_dataset.csv is in the Datasets folder, or run create_datasets.py first."
        )

    #ensure the csv is formatted correctly and not missing vital information 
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

    #Train-validation-split on the data 
    training = data[data["year"] <= TRAIN_THROUGH_YEAR].copy()
    validation = data[data["year"] == VALIDATION_YEAR].copy()
    testing = data[data["year"] == TEST_YEAR].copy()
    if training.empty or validation.empty or testing.empty:
        raise ValueError(
            "Expected non-empty training (<=2020), validation (2021), "
            "and test (2022) data splits."
        )

    #Selecting the threshold for the data 
    high_risk_threshold = training["peak_customers_out"].quantile(
        HIGH_RISK_QUANTILE
    )
    for split in (training, validation, testing):
        split["high_risk"] = (
            split["peak_customers_out"] >= high_risk_threshold
        ).astype(int)

    #Preprocessing for the data, using one-hot encoding for categorical features 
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

    #Specific pre_processor used for the tree-based models, which excludes standard scaling
    tree_preprocessor = ColumnTransformer(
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

    #Use pipelines to create the gradient boosting and random forest models 
    gb_model = Pipeline(
        [
            ("preprocess", tree_preprocessor),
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

    forest = Pipeline(
        [
            ("preprocess", tree_preprocessor),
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

    #seperate preprocessor for the Gradient Descent model, which uses a standardScaler
    #to standarize all features 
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
                            ("scale", StandardScaler()),
                        ]
                    ),
                    available_numeric,
                ),
            ]
    )

    #Use a pipeline to create the gradient descent model with the scaled preprocessor
    gd_model = Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "classifier",
                SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=0.0001,
                    max_iter=5000,
                    tol=0.0001,
                    learning_rate="optimal",
                    class_weight=None,
                    average=True,
                    random_state=42,
                ),
            ),
        ]
    )

    final_models = [gb_model, gd_model, forest]



    #Split the deata using previously defined parameters 
    x_train = training[feature_columns]
    x_validation = validation[feature_columns]
    x_test = testing[feature_columns]
    y_train = training["high_risk"]
    y_validation = validation["high_risk"]
    y_test = testing["high_risk"]
    if y_train.nunique() != 2 or y_validation.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Each time split must contain both normal and high-risk labels.")

    ##Runs each model against the test data and prints out the metrics for each 
    for i in range(3):
        #Select the appropriate model and save its name and abbreviation for file output 
        model = final_models[i]
        model_name = ""
        abbreviation = "" 
        if(i == 0):
            model_name = "Gradient Boosting"
            abbreviation = "gb"
        elif(i == 1):
            model_name = "Gradient Descent"
            abbreviation = "gd"
        else:
            model_name = "Random Forest"
            abbreviation = "Forest"

        print(f"Now running {model_name} model\n")

        #fit the model to the training data
        model.fit(x_train, y_train)
        #obtain vallidation probabilities based on the current model
        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        selected_threshold = 0

        beta = 1.5  

        #Tune the threshold based on the model
        #F2 score is used for gradient boosting to prioritze recall
        if(i == 0):
            selected_threshold = select_fbeta_threshold(
                y_validation, validation_probabilities, beta=beta
            )
        #F1 score is used for gradient descent and random forest to balance recall and precision
        else:
            selected_threshold = select_f1_threshold(
                y_validation, validation_probabilities
            )

        test_probabilities = model.predict_proba(x_test)[:, 1]

        #Get classification metrics for the current model 
        default_metrics, _ = classification_metrics(
            y_test,
            test_probabilities,
            0.5,
            f"{model_name} (default threshold)",
        )
        tuned_metrics, test_predictions = classification_metrics(
            y_test,
            test_probabilities,
            selected_threshold,
            f"{model_name} (validation Tuned threshold)",
        )

        #save metrics to a csv
        metrics = pd.DataFrame([default_metrics, tuned_metrics])
        metrics.to_csv(OUTPUT_DIR / f"{abbreviation}_classification_metrics.csv", index=False)

        #Display confusion matrix for each model
        confusion = confusion_matrix(y_test, test_predictions)
        display = ConfusionMatrixDisplay(
            confusion_matrix=confusion,
            display_labels=["Normal", "High-risk"],
        )
        display.plot(cmap="Blues")
        plt.title(
            f"{model_name} - 2022 Test Data "
            f"(validation threshold={selected_threshold:.3f})"
        )
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{abbreviation}_confusion_matrix_f2_beta={beta}.png", dpi=200)
        plt.close()

        #Plot the 
        test_precision, test_recall, _ = precision_recall_curve(
            y_test, test_probabilities
        )
        tuned_precision = tuned_metrics["precision"]
        tuned_recall = tuned_metrics["recall"]
        plt.figure(figsize=(8, 6))
        plt.plot(test_recall, test_precision, label=f"{model_name}")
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
        plt.savefig(OUTPUT_DIR / f"{abbreviation}_precision_recall_curve.png", dpi=200)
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
        test_output[f"{abbreviation}_prediction"] = test_predictions
        test_output.to_csv(
            OUTPUT_DIR / f"2022_{abbreviation}_test_predictions.csv", index=False
        )

        #plot feature importance for the random forest model
        if(i == 2):
            plot_feature_importance(model, available_numeric)
        
        joblib.dump(model, OUTPUT_DIR / f"{abbreviation}_model.joblib")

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
        print(f"Saved results to: {OUTPUT_DIR}\n")
    print(f"All models ran succesfully. Check {OUTPUT_DIR} to view the confusion matrices and classification metrics.")
    
if __name__ == "__main__":
    main()