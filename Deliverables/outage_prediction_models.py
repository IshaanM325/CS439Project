from pathlib import Path

##These libraries need to be installed, otherwise the code will produce an error##
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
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
#Run this file after create_datasets.py, otherwise you will recieve an error. 



BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output_files"
CLEANED_CSV = BASE_DIR / "Datasets" / "county_day_dataset.csv"

TRAIN_THROUGH_YEAR = 2020
VALIDATION_YEAR = 2021
TEST_YEAR = 2022
HIGH_RISK_QUANTILE = 0.75

def main():
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(
            f"{CLEANED_CSV} does not exist. Run create_datasets.py first."
        )
    
if __name__ == "__main__":
    main()